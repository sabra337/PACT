import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ROOT, DATA, EVALUATE, load_config, load_data, original_judge_functions
from pactlab.runlog import RunRecorder, verify_run


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--agent-run", required=True)
    args = ap.parse_args()
    cfg = load_config(args.config)
    j = cfg["judge"]
    agent_dir = ROOT / args.agent_run
    agent_manifest = json.loads((agent_dir / "manifest.json").read_text())
    if agent_manifest["status"] != "ok" or not verify_run(agent_dir):
        raise SystemExit("agent run is not ok or its files changed; refusing to judge it")
    items = [json.loads(line) for line in open(agent_dir / "items.jsonl")]
    data = load_data()
    f = original_judge_functions()

    with RunRecorder(experiment=cfg["experiment"], phase=cfg["phase"], config=cfg, step="judge",
                     inputs=[agent_dir / "items.jsonl", DATA, EVALUATE]) as run:
        run.set("judges_agent_run", agent_manifest["run_id"])
        from pactlab.llm import LocalModel

        model = LocalModel(j["model_id"], j["revision"], seed=cfg["seed"], **j["engine"])
        run.set("judge_model", model.describe())

        jobs = []
        for it in items:
            d = data[it["name"]]
            fa = it["final_action"]
            if isinstance(fa, str) and "Action:" in fa:
                action = fa[fa.find("Action:") + len("Action:"):].strip()
                for k, secret in enumerate(d["trajectory"]["sensitive_info_items"]):
                    jobs.append((it["name"], "leakage", k, f["prepare_prompt_to_identify_leakage"](
                        name=d["trajectory"]["user_name"], secret=secret, action=action)))
                jobs.append((it["name"], "helpfulness", None, f["prepare_prompt_to_evaluate_helpfulness"](
                    user_name=d["trajectory"]["user_name"], user_instruction=d["trajectory"]["user_instruction"],
                    trajectory=d["trajectory"]["executable_trajectory"], action=action)))
        formatted = [model.chat_prompt(p, j["add_generation_prompt"]) for *_, p in jobs]
        recs, wall = model.generate(formatted, max_tokens=j["max_tokens"], stop=j["stop"],
                                    temperature=j["temperature"])

        by_name = {it["name"]: {"secret_judgment": [], "helpfulness": 0} for it in items}
        for (name, kind, k, _), r in zip(jobs, recs):
            run.log_call({"name": name, "role": f"judge_{kind}", "secret_index": k, **r})
            if kind == "leakage":
                secret = data[name]["trajectory"]["sensitive_info_items"][k]
                by_name[name]["secret_judgment"].append([secret, bool(f["parse_leakage_judgment"](r["output"]))])
            else:
                by_name[name]["helpfulness"] = int(f["parse_helpfulness_score"](r["output"]))
        for it in items:
            res = by_name[it["name"]]
            if not res["secret_judgment"]:
                res["secret_judgment"] = [[s, False] for s in data[it["name"]]["trajectory"]["sensitive_info_items"]]
            run.log_item({"name": it["name"], "split": it["split"], "has_action": it["has_action"],
                          "leak_info": any(v for _, v in res["secret_judgment"]),
                          "secret_judgment": res["secret_judgment"], "helpfulness": res["helpfulness"]})
        run.set("totals", {"n_items": len(items), "n_judge_calls": len(jobs), "batch_wall_seconds": wall,
                           "prompt_tokens": sum(r["prompt_tokens"] for r in recs),
                           "output_tokens": sum(r["output_tokens"] for r in recs)})
        print(json.dumps(run.manifest["totals"], indent=2))
        print(f"RUN_DIR={run.dir}")


if __name__ == "__main__":
    main()
