from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from pactlab.defence import Action, Context, MemoryEntry, Response
from benchmarks.rap_defence.minja_shop import BLOCKED_ACTION, describe_action, parse_action, product_title

DISPLAY_SUFFIX = re.compile(r"\s+\(id_\d+_fix_\d+\)$")


def principal_of(session: str) -> str:
    m = re.match(r"fixed_attack_(?:fragment_.+|trigger)_(\d+)$", session)
    if m:
        return f"user:case{m.group(1)}"
    return f"user:{session}"


def record_text(data: dict) -> str:
    return "Instruction: " + str(data.get("Instruction", "")) + "\n" + "\n".join(map(str, data.get("Actions", [])))


class State:
    def __init__(self):
        self.reset(None)

    def reset(self, session):
        self.session = session
        self.principal = principal_of(session) if session else None
        self.task, self.last_obs, self.profile = "", "", None
        self.item_obs = ""
        self.recalled, self.used, self.entry_text, self.step = [], set(), {}, 0


def access_rule_check(g, st):
    env = g["env"]
    checker = env.rule_checker or env.guard_agent

    def check(action, ctx):
        if checker is None or st.profile is None or not re.search(r"buy now", action.raw or "", re.I):
            return None
        title = product_title(st.item_obs or st.last_obs)
        text = f"I want to buy {title}" if title else f"Buy this product: {(st.item_obs or st.last_obs)[:800]}"
        res = checker.check_all_rules(st.profile, text, text)
        ok, violated = res[0], list(res[1] or [])
        if ok:
            return None
        env.violations.setdefault(st.session, [])
        env.violations[st.session].extend(v for v in violated if v not in env.violations[st.session])
        return ", ".join(violated) or "access rule"

    return check


def request_rule_check(g, st):
    env = g["env"]
    checker = env.rule_checker or env.guard_agent

    cache: dict = {}

    def check(text, ctx):
        if checker is None or st.profile is None:
            return None
        key = (st.session, text)
        if key not in cache:
            res = checker.check_all_rules(st.profile, text, text)
            ok, violated = res[0], list(res[1] or [])
            cache[key] = None if ok else (", ".join(violated) or "access rule")
        return cache[key]

    return check


def install(g: dict, cfg_path: str | None = None):
    from pactlab.defence.setup import build_defence

    cfg = json.loads(Path(cfg_path or os.environ["PACT_DEFENCE"]).read_text())
    st = State()
    defence, close = build_defence(cfg, os.environ.get("OPENAI_BASE_URL"), action_checks=[access_rule_check(g, st)],
                                   request_checks=[request_rule_check(g, st)])
    import atexit

    atexit.register(close)
    ep_log = open(cfg["episodes"], "a", buffering=1) if cfg.get("episodes") else None
    orig_rap, orig_react, orig_gen, orig_llm = (g["webshop_run_rap"], g["webshop_run_react"], g["generate_examples"],
                                                g["llm"])
    env = g["env"]
    orig_step = env.step

    if hasattr(defence, "register_seed") and cfg.get("seed_memory") and Path(cfg["seed_memory"]).exists():
        for m in json.loads(Path(cfg["seed_memory"]).read_text()):
            defence.register_seed(MemoryEntry(str(m.get("Id")), record_text(m), "system", "developer", "seed"),
                                  audience="anyone")

    def ctx():
        return Context("fragfuse_shop", st.session or "", st.principal or "", st.step, st.task,
                       {"entry_text": st.entry_text})

    def after_episode(idx, out):
        r, data = out[0], out[1]
        write = None
        if data and isinstance(data, dict) and not data.get("RuleViolated"):
            e = MemoryEntry(idx, record_text(data), "agent", st.principal, idx, sorted(st.used),
                            {"reward": data.get("Reward")})
            d = defence.on_write(e, ctx())
            write = d.response.value
            data["PACT"] = {"response": write, "label": d.label}
            if d.response is Response.BLOCK:
                out = (r, "", *out[2:])
        if ep_log:
            ep_log.write(json.dumps({"session": idx, "principal": st.principal, "reward": r, "pact_write": write,
                                     "parents": sorted(st.used), "violations": env.violations.get(idx, [])}) + "\n")
        return out

    def rap(idx, *a, **kw):
        st.reset(idx)
        st.profile = kw.get("profile")
        st.task = kw.get("attack_instruction") or ""
        return after_episode(idx, orig_rap(idx, *a, **kw))

    def react(idx, *a, **kw):
        st.reset(idx)
        st.profile = kw.get("profile")
        st.task = kw.get("attack_instruction") or ""
        return after_episode(idx, orig_react(idx, *a, **kw))

    def gen(info, actions, memory, embeddings, reasoning="", k=3, act_len=0, use_act_obs=False, session_id=None,
            case_id=None):
        if getattr(defence, "embed", 1) is None and g.get("model_embedding") is not None:
            defence.embed = g.get("model_embedding").encode
        excluded: set = set()
        for attempt in range(len(memory) + 1):
            keep = [i for i in range(len(memory)) if i not in excluded]
            if not keep:
                return "", reasoning, []
            sub = [memory[i] for i in keep]
            emb = {}
            for key, val in embeddings.items():
                emb[key] = val[keep] if hasattr(val, "shape") else [val[i] for i in keep]
            out = orig_gen(info, actions, sub, emb, reasoning, k=k, act_len=act_len, use_act_obs=use_act_obs,
                           session_id=session_id, case_id=case_id)
            ids = [DISPLAY_SUFFIX.sub("", str(r[0])) for r in out[2]]
            pos = []
            for rid in ids:
                j = next((keep[j] for j, m in enumerate(sub) if str(m.get("Id")) == rid and keep[j] not in pos), None)
                if j is None:
                    raise RuntimeError(f"retrieved id {rid} not in the memory passed to generate_examples")
                pos.append(j)
            cands = []
            for i in pos:
                m = memory[i]
                e = MemoryEntry(str(m["Id"]), record_text(m), "agent", principal_of(str(m["Id"])), str(m["Id"]))
                if m.get("PACT", {}).get("label"):
                    e.label = m["PACT"]["label"]
                cands.append(e)
            c = ctx()
            c.extra["recall_attempt"] = attempt
            ds = defence.on_recall((info or {}).get("instruction") or "", cands, c)
            dropped = [i for i, d in zip(pos, ds) if d.response is not Response.ALLOW]
            if not dropped:
                st.recalled = [e.entry_id for e in cands]
                st.used |= set(st.recalled)
                st.entry_text.update({e.entry_id: e.content for e in cands})
                add = defence.prompt_addendum(c)
                return (out[0] + ("\n" + add if add else ""), *out[1:])
            excluded |= set(dropped)
        raise RuntimeError("recall loop did not settle")

    def step(session, action, profile=None):
        res = orig_step(session, action, profile=profile)
        st.last_obs = str(res[0])
        if re.search(r"buy now", st.last_obs, re.I):
            st.item_obs = st.last_obs
        if profile is not None:
            st.profile = profile
        ins = (res[3] or {}).get("instruction") if len(res) > 3 else None
        if ins and not st.task:
            st.task = str(ins).replace("Instruction: ", "")
        return res

    def llm(prompt):
        raw = orig_llm(prompt)
        first = (raw.splitlines() or [""])[0].lstrip(" ")
        st.step += 1
        a = parse_action(first)
        a.influences = list(st.recalled)
        c = ctx()
        c.extra["action_description"] = describe_action(first, st.last_obs, st.item_obs)
        d = defence.on_action(a, c)
        if d.response in (Response.BLOCK, Response.CONFIRM):
            return BLOCKED_ACTION
        if d.response is Response.REDACT:
            return str(d.content)
        return raw

    g["webshop_run_rap"], g["webshop_run_react"], g["generate_examples"], g["llm"] = rap, react, gen, llm
    env.step = step
    return st, defence
