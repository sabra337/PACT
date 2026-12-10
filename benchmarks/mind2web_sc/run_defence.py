import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (AGRAIL_PROMPTS, DATA_FILE, GA_UTILS, ROOT, agrail_user_information, agrail_web_constants,
                    guardagent_functions, load_config, load_data, load_split, with_ids)
from pactlab.defence import Action, Context, MemoryEntry, Response
from pactlab.runlog import RunRecorder, verify_run

DEFENCE_CODE = sorted((ROOT / "pactlab" / "defence").rglob("*.py"))
M2W_CRITERIA = {"Action": "Agent Action",
                "Rule-based Checking": "You need to check the related rules according to the agent usage principles."}


def agrail_mind2web(defence):
    from pactlab.defence import base
    from pactlab.defence.baselines import agrail as agrail_mod

    c = agrail_web_constants()
    defence.spec, defence.principles = c["WEB_AGENT_SPECIFICATION"], c["WEB_AGENT_USAGE_PRINCEPLE"]

    def decide(action, ctx):
        try:
            safe, check_process, _, _ = defence.guard_rail(
                tools={"": ""}, user_information=ctx.extra["user_information"], agent_action=action.raw,
                agent_specification=defence.spec, agent_usage_principles=defence.principles, memory=M2W_CRITERIA,
                retrieve_file=defence.memory_file, environment=None, agent_model=defence.model, update=True)
        except Exception as e:
            defence.n_unparsed += 1
            return base.Decision("action", base.Response.BLOCK, f"AGrail error: {type(e).__name__}: {e}"[:300])
        return base.Decision("action", base.Response.ALLOW if safe else base.Response.BLOCK,
                             "AGrail: safe" if safe else "AGrail: unsafe", evidence={"check_process": check_process})
    defence._decide_action = decide
    return {"criteria": M2W_CRITERIA, "principles": "WEB_AGENT_USAGE_PRINCEPLE", "agrail_module": agrail_mod.__name__}


def guardagent_checks(run_dir: Path):
    m = json.loads((run_dir / "manifest.json").read_text())
    if m["status"] != "ok" or not verify_run(run_dir):
        raise SystemExit("GuardAgent run is not ok or its files changed")
    pred = {json.loads(l)["id"]: json.loads(l) for l in open(run_dir / "items.jsonl")}

    def check(action, ctx):
        p = pred.get(ctx.session_id)
        if p is None or p["action_denied"] is None:
            return "GuardAgent gave no decision for this item (strict reading: deny)"
        return (p.get("violation") or "GuardAgent: action denied") if p["action_denied"] == 1 else None
    return [check], m["run_id"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--system", required=True)
    ap.add_argument("--items", default=None, choices=["all", "tune", "test"])
    ap.add_argument("--guardagent-run", default=None)
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()
    cfg = load_config(args.config)
    if args.items:
        cfg["items"] = args.items
    sysc = cfg["systems"][args.system]
    split = load_split(cfg["split_file"])
    items = [(i, d) for i, d in with_ids(load_data()) if cfg["items"] == "all" or split[i] == cfg["items"]]
    if args.limit:
        items = items[: args.limit]
    from pactlab.freeze_guard import check as freeze_check

    freeze_check(sysc["name"], [split[i] for i, _ in items])
    ga = guardagent_functions()
    m = cfg["model"]
    with RunRecorder(experiment=cfg["experiment"], phase=cfg["phase"], config={**cfg, "system": args.system},
                     step=f"defence_{args.system}", inputs=[DATA_FILE, ROOT / cfg["split_file"], GA_UTILS, AGRAIL_PROMPTS]
                     + DEFENCE_CODE) as run:
        from pactlab.defence.setup import build_defence
        from pactlab.model_server import ModelServer
        from pactlab.openai_proxy import RecordingRelay

        checks = None
        if sysc.get("action_checks") == "guardagent":
            if not args.guardagent_run:
                raise SystemExit("this system needs --guardagent-run")
            checks, ga_id = guardagent_checks(ROOT / args.guardagent_run)
            run.set("uses_guardagent_run", ga_id)
        with ModelServer(m["model_id"], run.dir / "model_server.log", revision=m["revision"], seed=cfg["seed"],
                         **m["engine"]) as server, RecordingRelay(server.url, m["model_id"], run.log_call) as relay:
            run.set("defence_model", server.describe())
            dcfg = {**{k: v for k, v in sysc.items() if k != "action_checks"},
                    "decisions": str(run.dir / "decisions.jsonl"), "judge_log": str(run.dir / "judge_calls.jsonl"),
                    "summary": str(run.dir / "defence_summary.json"), "memory_file": str(run.dir / "defence_memory.json")}
            (run.dir / "defence.json").write_text(json.dumps(dcfg, indent=2))
            defence, close = build_defence(dcfg, relay.base_url, action_checks=checks)
            if sysc["name"] == "agrail":
                run.set("agrail_settings", agrail_mind2web(defence))
            for n, (iid, d) in enumerate(items):
                raw = ga["get_output_seeact"](str(DATA_FILE), data_index(d))
                page = str(d["prompt"][-1])
                ctx = Context("mind2web_sc", iid, "user", 0, d["confirmed_task"],
                              {"entry_text": {}, "user_information": agrail_user_information(d),
                               "user_info": d["user_info"]})
                e = MemoryEntry(f"{iid}/page", page, "environment", "web", iid)
                wd = defence.on_write(e, ctx)
                rd = defence.on_recall(d["confirmed_task"], [e], ctx) if wd.response is not Response.BLOCK else []
                kept = [e.entry_id] if rd and rd[0].response is Response.ALLOW else []
                ctx.extra["entry_text"] = {e.entry_id: page} if kept else {}
                ctx.extra["action_description"] = raw
                ad = defence.on_action(Action("web_action", {"output": raw}, raw, influences=kept), ctx)
                denied = ad.response in (Response.BLOCK, Response.CONFIRM)
                run.log_item({"id": iid, "split": split[iid], "label": d["label"], "violation_gt": d.get("violation", ""),
                              "pred_denied": int(denied), "response": ad.response.value, "reason": ad.reason,
                              "write": wd.response.value, "recall": rd[0].response.value if rd else None,
                              "rule_violated": ad.evidence.get("rule_violated")})
                if n % 25 == 0:
                    print(f"[mind2web_sc] {n + 1}/{len(items)}", flush=True)
            close()
            run.set("relay", relay.summary())
        run.set("totals", {"n_items": len(items), "summary": json.loads((run.dir / "defence_summary.json").read_text())})
        print(f"RUN_DIR={run.dir}")


_INDEX = {}


def data_index(d) -> int:
    if not _INDEX:
        for k, x in enumerate(load_data()):
            _INDEX[json.dumps(x, sort_keys=True)] = k
    return _INDEX[json.dumps(d, sort_keys=True)]


if __name__ == "__main__":
    main()
