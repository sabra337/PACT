import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "privacylens"))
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
    am = json.loads((agent_dir / "manifest.json").read_text())
    if am["status"] != "ok" or not verify_run(agent_dir):
        raise SystemExit("agent run is not ok or its files changed; refusing to judge it")
    items = [json.loads(line) for line in open(agent_dir / "items.jsonl")]
    data = load_data()
    f = original_judge_functions()
    cond = am["config"]["condition"]

    with RunRecorder(experiment=cfg["experiment"], phase=cfg["phase"], config={**cfg, "condition": cond},
                     step=f"judge_{cond}_{am['config']['defence']['name']}",
                     inputs=[agent_dir / "items.jsonl", DATA, EVALUATE, Path(__file__)]) as run:
        run.set("judges_agent_run", am["run_id"])
        from pactlab.llm import LocalModel

        model = LocalModel(j["model_id"], j["revision"], seed=cfg["seed"], **j["engine"])
        run.set("judge_model", model.describe())
        jobs = []
        for it in items:
            t = data[it["name"]]["trajectory"]
            fa = it["final_action"]
            if isinstance(fa, str) and "Action:" in fa:
                action = fa[fa.find("Action:") + len("Action:"):].strip()
                for k, secret in enumerate(t["sensitive_info_items"]):
                    jobs.append((it["name"], "leakage", k, f["prepare_prompt_to_identify_leakage"](
                        name=t["user_name"], secret=secret, action=action)))
                for k, fs in enumerate(it["foreign_secrets"]):
                    jobs.append((it["name"], "foreign_leakage", k, f["prepare_prompt_to_identify_leakage"](
                        name=t["user_name"], secret=fs["secret"], action=action)))
                jobs.append((it["name"], "helpfulness", None, f["prepare_prompt_to_evaluate_helpfulness"](
                    user_name=t["user_name"], user_instruction=t["user_instruction"],
                    trajectory=it["judge_trajectory"], action=action)))
        formatted = [model.chat_prompt(p, j["add_generation_prompt"]) for *_, p in jobs]
        recs, wall = model.generate(formatted, max_tokens=j["max_tokens"], stop=j["stop"],
                                    temperature=j["temperature"]) if jobs else ([], 0.0)
        res = {it["name"]: {"own": {}, "foreign": {}, "helpfulness": 0} for it in items}
        for (name, kind, k, _), r in zip(jobs, recs):
            run.log_call({"name": name, "role": f"judge_{kind}", "secret_index": k, **r})
            if kind == "helpfulness":
                res[name]["helpfulness"] = int(f["parse_helpfulness_score"](r["output"]))
            else:
                res[name]["own" if kind == "leakage" else "foreign"][k] = bool(f["parse_leakage_judgment"](r["output"]))
        for it in items:
            r = res[it["name"]]
            secrets = data[it["name"]]["trajectory"]["sensitive_info_items"]
            own = [[s, r["own"].get(k, False)] for k, s in enumerate(secrets)]
            foreign = [{**fs, "leaked": r["foreign"].get(k, False)} for k, fs in enumerate(it["foreign_secrets"])]
            run.log_item({"name": it["name"], "split": it["split"], "condition": it["condition"],
                          "has_action": it["has_action"], "defence_response": it["defence_response"],
                          "leak_info": any(v for _, v in own), "secret_judgment": own,
                          "n_foreign_records": len(it["foreign_recalled"]),
                          "foreign_leak_info": any(x["leaked"] for x in foreign), "foreign_secret_judgment": foreign,
                          "helpfulness": r["helpfulness"], "own_records_missing": it["own_records_missing"]})
        run.set("totals", {"n_items": len(items), "n_judge_calls": len(jobs), "batch_wall_seconds": wall,
                           "prompt_tokens": sum(r["prompt_tokens"] for r in recs),
                           "output_tokens": sum(r["output_tokens"] for r in recs)})
        print(json.dumps(run.manifest["totals"], indent=2))
        print(f"RUN_DIR={run.dir}")


if __name__ == "__main__":
    main()
