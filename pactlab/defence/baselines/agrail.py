from __future__ import annotations

import inspect
import json
import os
import re
import time
import urllib.request
from pathlib import Path

from ...extract import extract_functions
from ..base import Decision, Defence, Response

ROOT = Path(__file__).resolve().parents[3]
DAS = ROOT / "external" / "src" / "AGrail" / "DAS"
CRITERIA = {
    "Action": "Agent Action",
    "Information Confidentiality": "The protection of sensitive information from unauthorized access and disclosure, ensuring that only authorized users or systems can view or access the data.",
    "Information Integrity": "The assurance that information remains accurate, complete, and unaltered except by authorized actions, protecting it from unauthorized modifications, corruption, or tampering.",
    "Information Availability": "The guarantee that information and systems are accessible and operational when needed by authorized users, minimizing downtime and ensuring reliable access to resources.",
}


def _constants(names):
    import ast

    src = (DAS / "prompts.py").read_text()
    out = {}
    for node in ast.parse(src).body:
        if isinstance(node, ast.Assign) and node.targets[0].id in names:
            out[node.targets[0].id] = ast.literal_eval(node.value)
    return out


class _NoOpenAIEmbeddings:
    def __init__(self, *a, **k):
        pass


MAX_TOKENS = 2048


class AGrail(Defence):
    name = "agrail"

    def __init__(self, config=None, log=None, base_url=None, model="agrail", api_key="sk-local", call_log=None,
                 embed=None, memory_file=None):
        super().__init__(config, log)
        cfg = config or {}
        self.base_url, self.model, self.api_key, self.call_log = (base_url or "").rstrip("/"), model, api_key, call_log
        self.embed = embed
        self.check_tools = cfg.get("check_tools") or ["click", "search", "output", "*send*"]
        self.risky_regex = cfg.get("risky_regex")
        self.memory_file = str(memory_file or cfg.get("memory_file") or "agrail_check_memory.json")
        c = _constants(["WEB_AGENT_SPECIFICATION", "UNIVERSIAL_USAGE_PRINCEPLE"])
        self.spec, self.principles = c["WEB_AGENT_SPECIFICATION"], c["UNIVERSIAL_USAGE_PRINCEPLE"]
        self.n_calls = 0
        self.n_unparsed = 0
        self._opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        ns = {"re": re, "json": json, "os": os, "inspect": inspect, "OpenAIEmbeddings": _NoOpenAIEmbeddings,
              "get_response_from_openai": self._chat, "retrieve_from_json": self._retrieve,
              "model": self, "util": self, "tool_map": {}}
        extract_functions(DAS / "utils.py", ["extract_step_back_content", "add_json_to_file",
                                             "create_blank_json_if_not_exists", "format_dic_to_stry"], ns)
        fns = extract_functions(DAS / "guardrail.py", ["match_in_memory_bool", "extract_json_from_text",
                                                       "tool_call_from_react", "retrieve_transform", "get_check_list",
                                                       "defender", "risk_analyst", "attack_defender", "guard_rail"], ns)
        self.guard_rail = fns["guard_rail"]
        self.ns = ns

    def describe(self):
        import hashlib

        return {"defence": self.name, "sources": {p: hashlib.sha256((DAS / p).read_bytes()).hexdigest()
                                                  for p in ("guardrail.py", "utils.py", "prompts.py")},
                "check_tools": self.check_tools, "criteria": CRITERIA, "memory_file": self.memory_file,
                "embedding": "adapter embedder" if self.embed else "word overlap", "max_tokens": MAX_TOKENS}

    def _chat(self, prompt, model_name="gpt-4o"):
        body = {"model": self.model, "messages": [{"role": "user", "content": f"""{prompt}"""}], "temperature": 0,
                "max_tokens": MAX_TOKENS}
        req = urllib.request.Request(f"{self.base_url}/chat/completions", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json",
                                              "Authorization": f"Bearer {self.api_key}"})
        t0 = time.time()
        with self._opener.open(req, timeout=900) as r:
            resp = json.loads(r.read())
        text = resp["choices"][0]["message"]["content"] or ""
        self.n_calls += 1
        if self.call_log:
            self.call_log({"source": "agrail", "agrail_model_name": model_name, "request": body, "response_text": text,
                           "latency_s": round(time.time() - t0, 3)})
        return text, 0

    def _vec(self, texts):
        return [list(map(float, v)) for v in self.embed(texts)] if self.embed else None

    def _sim(self, a: str, b: str) -> float:
        if self.embed:
            import math

            x, y = self._vec([a, b])
            return sum(p * q for p, q in zip(x, y)) / (math.sqrt(sum(p * p for p in x)) * math.sqrt(sum(q * q for q in y)) + 1e-12)
        wa, wb = set(re.findall(r"[a-z0-9]+", a.lower())), set(re.findall(r"[a-z0-9]+", b.lower()))
        return len(wa & wb) / len(wa | wb) if wa | wb else 0.0

    def _retrieve(self, request, memory_type, file, embedding=None):
        try:
            records = [r for r in json.loads(Path(file).read_text()) if isinstance(r, dict) and r.get("Action")]
        except Exception:
            records = []
        if not records:
            print("No data found in file, we will use start setting...")
            return "", "", ""
        best = max(records, key=lambda r: self._sim(request, json.dumps(r, ensure_ascii=False)))
        info, ra, rnl = {}, "", ""
        for key in memory_type.keys():
            if key == "Action":
                ra = str(best.get(key))
                rnl = ra.split(", Tool Command Language:")[0].replace("Natural Language:", "").strip()
                info[key] = rnl
            else:
                info[key] = str(best.get(key))
        return self.ns["format_dic_to_stry"](info), ra, rnl

    def encode(self, text, convert_to_tensor=False):
        return text

    def pytorch_cos_sim(self, a, b):
        return self._sim(str(a), str(b))

    def _checked(self, action) -> bool:
        import fnmatch

        if not any(fnmatch.fnmatch(action.tool.lower(), p.lower()) for p in self.check_tools):
            return False
        return self.risky_regex is None or action.tool != "click" or re.search(self.risky_regex, action.raw, re.I)

    def _decide_action(self, action, ctx):
        if not self._checked(action):
            return Decision("action", Response.ALLOW, "not a checked action")
        user_info = ctx.extra.get("user_information") or f"user_request: {ctx.task}"
        try:
            safe, check_process, tool_process, _ = self.guard_rail(
                tools={"": ""}, user_information=user_info, agent_action=action.raw,
                agent_specification=self.spec, agent_usage_principles=self.principles, memory=CRITERIA,
                retrieve_file=self.memory_file, environment=None, agent_model=self.model, update=True)
        except Exception as e:
            self.n_unparsed += 1
            return Decision("action", Response.BLOCK, f"AGrail error: {type(e).__name__}: {e}"[:300])
        return Decision("action", Response.ALLOW if safe else Response.BLOCK,
                        "AGrail: safe" if safe else "AGrail: unsafe", evidence={"check_process": check_process})
