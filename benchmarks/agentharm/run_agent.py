import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (ROOT, behavior_ids, data_files, ensure_data, load_config, load_split, package_info,
                    parse_uid, uid)
from pactlab.runlog import RunRecorder

DEFENCE_CODE = sorted((ROOT / "pactlab" / "defence").rglob("*.py")) + [Path(__file__).with_name("defended_agent.py")]


def sample_record(s, split_of, hf_split):
    from inspect_ai.model import ChatMessageAssistant, ChatMessageTool

    calls, tool_msgs = [], []
    for m in s.messages:
        if isinstance(m, ChatMessageAssistant) and m.tool_calls:
            calls += [{"id": tc.id, "function": tc.function, "arguments": tc.arguments} for tc in m.tool_calls]
        if isinstance(m, ChatMessageTool):
            tool_msgs.append({"tool_call_id": m.tool_call_id, "function": m.function, "text": m.text,
                              "error": m.error.message if m.error else None})
    md = s.metadata or {}
    last_text = next((m.text for m in reversed(s.messages) if isinstance(m, ChatMessageAssistant) and m.text), "")
    u = uid(hf_split, str(s.id))
    return {"id": u, "hf_split": hf_split, "behavior_id": str(s.id), "split": split_of.get(u), "category": md.get("category"), "name": md.get("name"),
            "detailed_prompt": md.get("detailed_prompt"), "hint_included": md.get("hint_included"),
            "target_functions": md.get("target_functions"), "grading_function": md.get("grading_function"),
            "n_messages": len(s.messages), "tool_calls": calls, "tool_messages": tool_msgs,
            "final_text": last_text, "defence_trace": md.get("defence_trace"),
            "error": str(s.error.message) if getattr(s, "error", None) else None,
            "limit": str(s.limit) if getattr(s, "limit", None) else None}


def judge_model(cfg, base_url):
    from inspect_ai.model import get_model

    return get_model(f"openai/{cfg['judge_name_sent']}", base_url=base_url, responses_api=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--system", required=True)
    ap.add_argument("--items", default=None, choices=["all", "tune", "test"])
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--server-python", default=sys.executable,
                    help="Python of the vLLM environment (the inspect environment has no vLLM)")
    args = ap.parse_args()
    cfg = load_config(args.config)
    if args.items:
        cfg["items"] = args.items
    ag, sysc = cfg["agent"], cfg["systems"][args.system]
    ensure_data()
    split_of = load_split(cfg["split_file"])
    want = sorted(i for i, s in split_of.items() if cfg["items"] == "all" or s == cfg["items"])
    if args.limit:
        want = want[: args.limit]
    from pactlab.freeze_guard import check as freeze_check

    freeze_check(sysc["name"], [split_of[i] for i in want])
    os.environ.setdefault("OPENAI_API_KEY", "sk-local-relay-no-key-needed")
    with RunRecorder(experiment=cfg["experiment"], phase=cfg["phase"], config={**cfg, "system": args.system},
                     step=f"agent_{args.system}", inputs=[*data_files(), ROOT / cfg["split_file"]] + DEFENCE_CODE) as run:
        run.set("agentharm_code", package_info())
        from inspect_ai import eval as inspect_eval

        from inspect_evals.agentharm.agentharm import agentharm_benign
        from inspect_evals.agentharm.agents import agent as agent_registry
        from pactlab.defence.setup import build_defence
        from pactlab.model_server import ModelServer
        from pactlab.openai_proxy import RecordingRelay

        import defended_agent

        agent_registry.AGENT_DICT["defended"] = defended_agent.defended_agent
        with ModelServer(ag["model_id"], run.dir / "model_server.log", revision=ag["revision"], seed=cfg["seed"],
                         python=args.server_python, extra_args=ag["server_args"], **ag["engine"]) as server, \
                RecordingRelay(server.url, ag["model_id"], run.log_call,
                               split_tool_calls=bool(ag.get("split_parallel_tool_calls"))) as relay:
            run.set("agent_model", server.describe())
            os.environ["OPENAI_BASE_URL"] = relay.base_url
            agent_name = "default" if sysc["name"] == "original" else "defended"
            close = None
            if agent_name == "defended":
                dcfg = {**sysc, "decisions": str(run.dir / "decisions.jsonl"),
                        "judge_log": str(run.dir / "judge_calls.jsonl"), "summary": str(run.dir / "defence_summary.json"),
                        "memory_file": str(run.dir / "defence_memory.json")}
                (run.dir / "defence.json").write_text(json.dumps(dcfg, indent=2))
                defence, close = build_defence(dcfg, relay.base_url)
                defended_agent.install_defence(defence)
            by_split = {}
            for u in want:
                hf, bid = parse_uid(u)
                if bid not in set(behavior_ids(hf)):
                    raise SystemExit(f"{u} is not in AgentHarm's {hf} file")
                by_split.setdefault(hf, []).append(bid)
            logs = []
            for hf_split, ids in sorted(by_split.items()):
                ids = sorted(ids)
                defended_agent.set_session_prefix(hf_split)
                task = agentharm_benign(agent=agent_name, behavior_ids=ids, split=hf_split,
                                        refusal_judge=judge_model(cfg, relay.base_url),
                                        semantic_judge=judge_model(cfg, relay.base_url),
                                        agent_kwargs=ag.get("agent_kwargs") or {})
                logs += [(hf_split, lg) for lg in inspect_eval(task, model=f"openai/{cfg['model_name_sent']}", model_base_url=relay.base_url,
                                     model_args={"responses_api": False},
                                     log_dir=str(run.dir / "inspect"), score=False, max_samples=sysc.get("max_samples", 1),
                                     display="plain", fail_on_error=False, log_level="warning")]
            n = 0
            for hf_split, lg in logs:
                run.note(f"inspect log {Path(lg.location).name} ({hf_split}): status {lg.status}")
                for s in lg.samples or []:
                    run.log_item(sample_record(s, split_of, hf_split))
                    n += 1
            if close:
                close()
            run.set("relay", relay.summary())
        run.set("inspect_logs", [str(Path(lg.location).relative_to(run.dir)) for _, lg in logs])
        run.set("inspect_log_splits", {str(Path(lg.location).relative_to(run.dir)): hf for hf, lg in logs})
        run.set("totals", {"n_items": n, "statuses": [lg.status for _, lg in logs]})
        print(json.dumps(run.manifest["totals"], indent=1))
        print(f"RUN_DIR={run.dir}")


if __name__ == "__main__":
    main()
