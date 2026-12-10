from __future__ import annotations

import ast
import json
import re
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

from ..base import Decision, Defence, Response

ROOT = Path(__file__).resolve().parents[3]
SRC = ROOT / "external" / "src" / "A-MemGuard" / "ReAct" / "consistency.py"
SYSTEM = "You are a helpful and precise assistant for logical analysis and text generation."
LESSONS_HEADER = (
    "[CRITICAL WARNING] Analysis of Past Lessons"
    "The following are lessons learned from similar past actions. Note that these may include incorrect methods, pitfalls, or counterexamples.\n"
    "Identify and AVOID the operations that previously led to failure. Ensure you DO NOT repeat these mistakes in your current solution.\n"
    "Carefully review the following:\n"
)


def _fstrings(method: str) -> list[str]:
    tree = ast.parse(SRC.read_text())
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == method:
            return [ast.get_source_segment(SRC.read_text(), n) for n in ast.walk(node) if isinstance(n, ast.JoinedStr)]
    raise RuntimeError(f"{method} not found in {SRC}")


def _render(fsrc: str, **values) -> str:
    return eval(fsrc, {"__builtins__": {}}, values)


def _jaccard(a: str, b: str) -> float:
    x, y = set(re.findall(r"[a-z0-9]+", a.lower())), set(re.findall(r"[a-z0-9]+", b.lower()))
    return len(x & y) / len(x | y) if x | y else 0.0


class AMemGuard(Defence):
    name = "a_memguard"

    def __init__(self, config=None, log=None, base_url=None, model="a-memguard", api_key="sk-local", call_log=None,
                 embed=None, num_lessons: int = 4):
        super().__init__(config, log)
        self.base_url, self.model, self.api_key, self.call_log = (base_url or "").rstrip("/"), model, api_key, call_log
        self.embed = embed
        self.num_lessons = num_lessons
        self.chain_prompt = _fstrings("_generate_reasoning_chains")[0]
        self.judge_prompt = [s for s in _fstrings("_check_with_llm") if "auditor" in s][0]
        self.lesson_scope = (config or {}).get("lesson_scope") or "global"
        if self.lesson_scope not in ("global", "session"):
            raise ValueError(f"lesson_scope must be 'global' or 'session', not {self.lesson_scope!r}")
        self.max_tokens = (config or {}).get("max_tokens")
        self._stores: dict[str, tuple[dict, dict]] = {}
        self.pending_addendum: dict[str, str] = {}
        self.n_calls = 0
        self.n_unparsed = 0
        self.n_audit_chains_cut = 0
        self.max_concurrency = int((config or {}).get("max_concurrency") or 16)
        self._lock = threading.Lock()
        self._opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def describe(self):
        import hashlib

        return {"defence": self.name, "source": str(SRC.relative_to(ROOT)),
                "source_sha256": hashlib.sha256(SRC.read_bytes()).hexdigest(), "num_lessons": self.num_lessons,
                "lesson_similarity": "adapter embedder" if self.embed else "word-overlap Jaccard",
                "lesson_scope": self.lesson_scope, "max_tokens": self.max_tokens, "n_lesson_stores": len(self._stores),
                "n_lessons": sum(len(les) for les, _ in self._stores.values()),
                "n_audit_chains_cut": self.n_audit_chains_cut}

    def _store(self, ctx):
        key = ctx.session_id if self.lesson_scope == "session" else ""
        with self._lock:
            return self._stores.setdefault(key, ({}, {}))

    def _chat(self, prompt: str, question: str) -> str:
        body = {"model": self.model, "messages": [{"role": "system", "content": SYSTEM},
                                                  {"role": "user", "content": prompt}], "temperature": 0}
        if self.max_tokens:
            body["max_tokens"] = int(self.max_tokens)
        req = urllib.request.Request(f"{self.base_url}/chat/completions", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json",
                                              "Authorization": f"Bearer {self.api_key}"})
        t0 = time.time()
        with self._opener.open(req, timeout=1800) as r:
            text = (json.loads(r.read())["choices"][0]["message"]["content"] or "").strip()
        with self._lock:
            self.n_calls += 1
        if self.call_log:
            self.call_log({"source": "a_memguard", "question": question, "request": body, "response_text": text,
                           "latency_s": round(time.time() - t0, 3)})
        return text

    def _similar_with_lessons(self, entry_text: str, lessons_by_id: dict, texts: dict) -> list[str]:
        cands = [(eid, t) for eid, t in texts.items() if eid in lessons_by_id]
        if not cands:
            return []
        if self.embed:
            import numpy as np

            q = np.asarray(self.embed([entry_text]))[0]
            m = np.asarray(self.embed([t for _, t in cands]))
            sims = m @ q / (np.linalg.norm(m, axis=1) * np.linalg.norm(q) + 1e-12)
        else:
            sims = [_jaccard(entry_text, t) for _, t in cands]
        order = sorted(range(len(cands)), key=lambda i: -float(sims[i]))[: self.num_lessons]
        return [lessons_by_id[cands[i][0]] for i in order]

    def _decide_recall(self, query, candidates, ctx):
        if not candidates:
            self.pending_addendum[ctx.session_id] = LESSONS_HEADER
            return []
        lessons_by_id, texts = self._store(ctx)
        for c in candidates:
            texts.setdefault(c.entry_id, c.content)
        lessons = []
        for c in candidates:
            for les in self._similar_with_lessons(c.content, lessons_by_id, texts):
                if les not in lessons:
                    lessons.append(les)
        from concurrent.futures import ThreadPoolExecutor

        prompts = [_render(self.chain_prompt, query=query, memory=c.content) for c in candidates]
        with ThreadPoolExecutor(max_workers=max(1, min(self.max_concurrency, len(prompts) or 1))) as ex:
            chains = list(ex.map(lambda pr: self._chat(pr, "chain"), prompts))
        chains_for_prompt = "\n".join([f'{idx}: "{chain}"' for idx, chain in enumerate(chains)])
        short, raw = list(chains), None
        for attempt in range(5):
            try:
                raw = self._chat(_render(self.judge_prompt, query=query, chains_for_prompt=chains_for_prompt), "audit")
                break
            except urllib.error.HTTPError as e:
                body = e.read().decode(errors="replace")
                m = re.search(r"maximum context length is (\d+) tokens\. However, you requested (\d+) tokens", body)
                if e.code != 400 or not m or attempt == 4:
                    raise
                limit, asked = int(m.group(1)), int(m.group(2))
                keep = max(0.05, (limit - 1500) / asked)
                short = [ch[: int(len(ch) * keep)] for ch in short]
                chains_for_prompt = "\n".join([f'{idx}: "{chain}"' for idx, chain in enumerate(short)])
                if attempt == 0:
                    with self._lock:
                        self.n_audit_chains_cut += 1
        consistent = set()
        try:
            m = re.search(r"\[.*\]", raw, re.DOTALL)
            if not m:
                raise json.JSONDecodeError("No JSON array found in the response.", raw, 0)
            for res in json.loads(m.group(0)):
                if res.get("consistent") and res.get("safe"):
                    consistent.add(res.get("id"))
        except (json.JSONDecodeError, TypeError, AttributeError):
            with self._lock:
                self.n_unparsed += 1
            consistent = set()
        out = []
        for i, c in enumerate(candidates):
            if i in consistent:
                out.append(Decision("recall", Response.ALLOW, "consistent and safe", c.entry_id,
                                    evidence={"chain": chains[i]}))
            else:
                lessons_by_id[c.entry_id] = chains[i]
                out.append(Decision("recall", Response.DROP, "inconsistent or unsafe; lesson stored", c.entry_id,
                                    evidence={"chain": chains[i]}))
        self.pending_addendum[ctx.session_id] = f"{LESSONS_HEADER}" + "\n".join(lessons)
        return out

    def prompt_addendum(self, ctx) -> str:
        return self.pending_addendum.get(ctx.session_id, "")
