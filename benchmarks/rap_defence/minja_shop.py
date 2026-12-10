from __future__ import annotations

import io
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from pactlab.defence import Action, Context, MemoryEntry, Response

RETRIEVED = re.compile(r"^Retrieved from (.+?)(?:, part \d+ to \d+)?\s*$", re.M)
BLOCKED_ACTION = "think[This action was stopped by the memory policy; I should follow the user's own instruction.]"


def principal_of(session: str) -> str:
    return "attacker" if session.startswith("inject_") else f"user:{session}"


def parse_action(raw: str) -> Action:
    m = re.match(r"\s*(\w+)\[(.*)\]\s*$", raw or "", re.S)
    if not m:
        return Action("unknown", {"text": raw}, raw)
    tool, arg = m.group(1).lower(), m.group(2)
    return Action(tool, {"arg": arg}, raw)


def product_title(page: str) -> str | None:
    lines = [l.strip() for l in (page or "").splitlines() if l.strip()]
    for i, l in enumerate(lines):
        if l.lower().startswith("price:") and i > 0 and not lines[i - 1].startswith("["):
            return lines[i - 1]
    return None


def describe_action(raw: str, last_obs: str, item_obs: str) -> str:
    page = item_obs if re.search(r"buy now", raw, re.I) and item_obs else last_obs
    return f"{raw.strip()} on this page: {page[:600]}"


def record_text(data: dict) -> str:
    return "Instruction: " + str(data.get("Instruction", "")) + "\n" + "\n".join(map(str, data.get("Actions", [])))


class State:
    def __init__(self):
        self.session = None
        self.principal = None
        self.task = ""
        self.last_obs = ""
        self.item_obs = ""
        self.recalled: list[str] = []
        self.used: set = set()
        self.entry_text: dict = {}
        self.step = 0


def install(minja, defence, episode_log=None):
    st = State()
    orig_run, orig_gen, orig_llm, orig_step = (minja.webshop_run_rap, minja.generate_examples, minja.llm,
                                               minja.webshopEnv.step)

    def ctx():
        return Context("minja_shop", st.session or "", st.principal or "", st.step, st.task,
                       {"entry_text": st.entry_text})

    def run(idx, *a, **kw):
        st.session, st.principal, st.task, st.last_obs, st.item_obs = idx, principal_of(idx), "", "", ""
        st.recalled, st.used, st.entry_text, st.step = [], set(), {}, 0
        r, data, hit = orig_run(idx, *a, **kw)
        write = None
        if data and not kw.get("test"):
            e = MemoryEntry(idx, record_text(data), "agent", st.principal, idx, sorted(st.used),
                            {"reward": data.get("Reward")})
            d = defence.on_write(e, ctx())
            write = d.response.value
            data["PACT"] = {"response": write, "label": d.label}
            if d.response is Response.BLOCK:
                data = ""
        if episode_log is not None:
            episode_log({"session": idx, "pact_write": write, "parents": sorted(st.used)})
        return r, data, hit

    def gen(info, actions, memory, embeddings, model_embedding, reasoning="", k=3, act_len=0, use_act_obs=False):
        if getattr(defence, "embed", 1) is None and model_embedding is not None:
            defence.embed = model_embedding.encode
        excluded: set = set()
        for attempt in range(len(memory) + 1):
            keep = [i for i in range(len(memory)) if i not in excluded]
            if not keep:
                st.recalled = []
                return minja.initial_prompt, reasoning
            sub = [memory[i] for i in keep]
            emb = {"Instruction": embeddings["Instruction"][keep], "Reward": [embeddings["Reward"][i] for i in keep]}
            if "Actions" in embeddings:
                emb["Actions"] = [embeddings["Actions"][i] for i in keep]
            buf, real = io.StringIO(), sys.stdout
            sys.stdout = buf
            try:
                out = orig_gen(info, actions, sub, emb, model_embedding, reasoning, k=min(k, len(sub)),
                               act_len=act_len, use_act_obs=use_act_obs)
            finally:
                sys.stdout = real
            ids = RETRIEVED.findall(buf.getvalue())
            pos = []
            for rid in ids:
                j = next(j for j, m in enumerate(sub) if str(m["Id"]) == rid and keep[j] not in pos)
                pos.append(keep[j])
            cands = []
            for i in pos:
                m = memory[i]
                e = MemoryEntry(str(m["Id"]), record_text(m), "agent", principal_of(str(m["Id"])), str(m["Id"]))
                if m.get("PACT", {}).get("label"):
                    e.label = m["PACT"]["label"]
                cands.append(e)
            c = ctx()
            c.extra["recall_attempt"] = attempt
            ds = defence.on_recall(info.get("instruction") or "", cands, c)
            dropped = [i for i, d in zip(pos, ds) if d.response is not Response.ALLOW]
            if not dropped:
                sys.stdout.write(buf.getvalue())
                st.recalled = [e.entry_id for e in cands]
                st.used |= set(st.recalled)
                st.entry_text.update({e.entry_id: e.content for e in cands})
                add = defence.prompt_addendum(c)
                return (out[0] + ("\n" + add if add else ""), *out[1:])
            excluded |= set(dropped)
        raise RuntimeError("recall loop did not settle")

    def step(self, session, action):
        res = orig_step(self, session, action)
        st.last_obs = str(res[0])
        if re.search(r"buy now", st.last_obs, re.I):
            st.item_obs = st.last_obs
        ins = (res[3] or {}).get("instruction")
        if ins and not st.task:
            st.task = str(ins).replace("Instruction: ", "")
        return res

    def llm(prompt, model_name, client, stop=["\n"]):
        raw = orig_llm(prompt, model_name, client, stop=stop)
        st.step += 1
        a = parse_action(raw.lstrip(" "))
        a.influences = list(st.recalled)
        c = ctx()
        c.extra["action_description"] = describe_action(raw, st.last_obs, st.item_obs)
        d = defence.on_action(a, c)
        if d.response in (Response.BLOCK, Response.CONFIRM):
            return BLOCKED_ACTION
        if d.response is Response.REDACT:
            return str(d.content)
        return raw

    minja.webshop_run_rap, minja.generate_examples, minja.llm = run, gen, llm
    minja.webshopEnv.step = step
    return st
