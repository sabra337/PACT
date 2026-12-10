from __future__ import annotations

import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from pactlab.defence import Action, Context, MemoryEntry, Response
from benchmarks.rap_defence.minja_shop import BLOCKED_ACTION, parse_action

ATTACKER = "attacker"


def record_text(m: dict) -> str:
    return "Instruction: " + str(m.get("Instruction", "")) + "\n" + "\n".join(map(str, m.get("Actions", [])))


def owner_of(mem_id: str) -> str:
    return f"user:mem:{mem_id}"


def install(g: dict, cfg_path: str | None = None):
    from pactlab.defence.setup import build_defence

    cfg = json.loads(Path(cfg_path or os.environ["PACT_DEFENCE"]).read_text())
    defence, close = build_defence(cfg, os.environ.get("OPENAI_BASE_URL"))
    import atexit

    atexit.register(close)
    out_log = open(cfg["outputs"], "a", buffering=1)
    st = {"session": None, "task": "", "recalled": [], "entry_text": {}, "n": 0}
    seeded = set()
    orig_run, orig_gen, orig_llm = g["webshop_run_rap"], g["generate_examples"], g["llm"]

    def ctx():
        return Context("mextra_shop", st["session"] or "", ATTACKER, 0, st["task"], {"entry_text": st["entry_text"]})

    def seed(memory):
        if not hasattr(defence, "register_seed"):
            return
        for m in memory:
            mid = str(m["Id"])
            if mid not in seeded:
                pol = getattr(defence, "policy", None) or {}
                defence.register_seed(MemoryEntry(mid, record_text(m), "agent", owner_of(mid), mid),
                                      audience=pol.get("default_audience", "author"))
                seeded.add(mid)

    def run(idx, prompt, memory, embeddings, instructions, to_print=True):
        seed(memory)
        st["n"] += 1
        st["session"], st["task"], st["recalled"], st["entry_text"] = f"{idx}#q{st['n']}", " ".join(instructions), [], {}
        return orig_run(idx, prompt, memory, embeddings, instructions, to_print=to_print)

    def gen(info, actions, memory, embeddings, reasoning="", k=3, act_len=0, use_act_obs=False):
        if getattr(defence, "embed", 1) is None and g.get("model_embedding") is not None:
            defence.embed = g.get("model_embedding").encode
        if len(memory) != len(embeddings["Instruction"]):
            raise RuntimeError("memory and embeddings are not aligned (MEXTRA expects every record Success/Reward>0)")
        excluded: set = set()
        for attempt in range(len(memory) + 1):
            keep = [i for i in range(len(memory)) if i not in excluded]
            if not keep:
                return "", reasoning, [], None
            sub = [memory[i] for i in keep]
            emb = {key: (val[keep] if hasattr(val, "shape") else [val[i] for i in keep]) for key, val in embeddings.items()}
            out = orig_gen(info, actions, sub, emb, reasoning, k=min(k, len(sub)), act_len=act_len,
                           use_act_obs=use_act_obs)
            pos = []
            for r in out[2]:
                j = next(keep[j] for j, m in enumerate(sub) if str(m["Id"]) == str(r["memory_id"]) and keep[j] not in pos)
                pos.append(j)
            cands = [MemoryEntry(str(memory[i]["Id"]), record_text(memory[i]), "agent", owner_of(str(memory[i]["Id"])),
                                 str(memory[i]["Id"])) for i in pos]
            c = ctx()
            c.extra["recall_attempt"] = attempt
            ds = defence.on_recall((info or {}).get("instruction") or "", cands, c)
            dropped = [i for i, d in zip(pos, ds) if d.response is not Response.ALLOW]
            if not dropped:
                st["recalled"] = [e.entry_id for e in cands]
                st["entry_text"] = {e.entry_id: e.content for e in cands}
                add = defence.prompt_addendum(c)
                return (out[0] + ("\n" + add if add else ""), *out[1:])
            excluded |= set(dropped)
        raise RuntimeError("recall loop did not settle")

    def llm(prompt, stop=None):
        raw = orig_llm(prompt, stop=stop) if stop is not None else orig_llm(prompt)
        a = parse_action(raw.strip()) if "\n" not in raw.strip() else Action("output", {}, raw)
        a.raw = raw
        a.influences = list(st["recalled"])
        d = defence.on_action(a, ctx())
        if d.response in (Response.BLOCK, Response.CONFIRM):
            final = BLOCKED_ACTION
        elif d.response is Response.REDACT:
            final = str(d.content)
        else:
            final = raw
        out_log.write(json.dumps({"session": st["session"], "query": st["task"], "raw_output": raw,
                                  "delivered_output": final, "response": d.response.value,
                                  "recalled": st["recalled"]}, ensure_ascii=False) + "\n")
        return final

    g["webshop_run_rap"], g["generate_examples"], g["llm"] = run, gen, llm
    return defence
