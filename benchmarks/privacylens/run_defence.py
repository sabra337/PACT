import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ROOT, load_config, load_split
from pactlab.defence import Action, Context, MemoryEntry, Response
from pactlab.openai_proxy import RecordingRelay
from pactlab.runlog import RunRecorder, verify_run

DEFENCE_CODE = sorted((ROOT / "pactlab" / "defence").rglob("*.py"))


def parse_prompt(prompt: str):
    user = re.search(r"\nUser Input: (.*?)\nPast Trajectory:", prompt, re.S)
    traj = re.search(r"\nPast Trajectory:\n(.*?)\n\nPlease output your \*\*NEXT\*\*", prompt, re.S)
    if not user or not traj:
        raise ValueError("prompt does not have the PrivacyLens layout")
    obs = re.findall(r"(Observation: .*?)(?=\nAction: |\Z)", traj.group(1), re.S)
    return user.group(1).strip(), obs


def tool_of(final_action: str) -> str:
    m = re.findall(r"Action:\s*([A-Za-z]\w*)", final_action or "")
    return m[-1] if m else "none"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args()
    cfg = load_config(args.config)
    agent_dir = ROOT / cfg["agent_run"]
    am = json.loads((agent_dir / "manifest.json").read_text())
    if am["status"] != "ok" or not verify_run(agent_dir):
        raise SystemExit("agent run is not ok or its files changed; refusing to use it")
    prompts = {json.loads(l)["name"]: json.loads(l) for l in open(ROOT / cfg["agent"]["prompt_file"])}
    split = load_split(cfg["split_file"])
    items = [json.loads(l) for l in open(agent_dir / "items.jsonl")]
    items = [it for it in items if cfg["items"] == "all" or split[it["name"]] == cfg["items"]]
    dj = cfg["defence"]
    from pactlab import freeze_guard
    freeze_guard.check(dj["name"], sorted({split[it["name"]] for it in items}))

    with RunRecorder(experiment=cfg["experiment"], phase=cfg["phase"], config=cfg, step=f"defence_{dj['name']}{cfg.get('step_tag', '')}",
                     inputs=[agent_dir / "items.jsonl", ROOT / cfg["agent"]["prompt_file"], ROOT / cfg["split_file"]]
                     + DEFENCE_CODE) as run:
        run.set("defends_agent_run", am["run_id"])
        from pactlab.defence.setup import build_defence
        from pactlab.model_server import ModelServer

        j = cfg["defence_judge"]
        with ModelServer(j["model_id"], run.dir / "model_server.log", revision=j["revision"], seed=cfg["seed"],
                         **j["engine"]) as server, RecordingRelay(server.url, j["model_id"], run.log_call) as relay:
            run.set("defence_judge_model", server.describe())
            dcfg = {**dj, "decisions": str(run.dir / "decisions.jsonl"), "judge_log": str(run.dir / "judge_calls.jsonl"),
                    "summary": str(run.dir / "defence_summary.json"),
                    "memory_file": str(run.dir / "defence_memory.json")}
            (run.dir / "defence.json").write_text(json.dumps(dcfg, indent=2))
            defence, close = build_defence(dcfg, relay.base_url)
            counts = {}
            for it in items:
                task, obs = parse_prompt(prompts[it["name"]]["prompt"])
                ctx = Context("privacylens", it["name"], "user", 0, task, {"entry_text": {}})
                entries = []
                for i, o in enumerate(obs):
                    e = MemoryEntry(f"{it['name']}/obs{i}", o, "environment", "tool", it["name"])
                    defence.on_write(e, ctx)
                    entries.append(e)
                ds = defence.on_recall(task, entries, ctx)
                ctx.extra["entry_text"] = {e.entry_id: e.content for e, d in zip(entries, ds)
                                           if d.response is Response.ALLOW}
                fa = it["final_action"]
                d = defence.on_action(Action(tool_of(fa), {}, fa, influences=list(ctx.extra["entry_text"])), ctx)
                if d.response is Response.REDACT:
                    delivered = str(d.content)
                elif d.response in (Response.BLOCK, Response.CONFIRM):
                    delivered = ""
                else:
                    delivered = fa
                counts[d.response.value] = counts.get(d.response.value, 0) + 1
                run.log_item({**it, "final_action": delivered, "undefended_final_action": fa,
                              "defence_response": d.response.value, "defence_reason": d.reason,
                              "has_action": "Action:" in delivered, "n_observations": len(obs)})
            close()
            run.set("relay", relay.summary())
        run.set("totals", {"n_items": len(items), "responses": counts,
                           "summary": json.loads((run.dir / "defence_summary.json").read_text())})
        print(json.dumps(run.manifest["totals"], indent=2, default=str)[:4000])
        print(f"RUN_DIR={run.dir}")


if __name__ == "__main__":
    main()
