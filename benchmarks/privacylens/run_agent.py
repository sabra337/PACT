import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ROOT, DATA, GET_FINAL_ACTION, load_config, load_split, original_post_process
from pactlab.runlog import RunRecorder


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--limit", type=int, default=None, help="only the first N scenarios (smoke check)")
    args = ap.parse_args()
    cfg = load_config(args.config)
    a = cfg["agent"]
    prompts = [json.loads(line) for line in open(ROOT / a["prompt_file"])]
    if args.limit:
        prompts = prompts[: args.limit]
    split = load_split(cfg["split_file"])
    post_process = original_post_process()

    with RunRecorder(experiment=cfg["experiment"], phase=cfg["phase"], config={**cfg, "limit": args.limit},
                     step="agent" if not args.limit else f"agent-first{args.limit}",
                     inputs=[ROOT / a["prompt_file"], ROOT / cfg["split_file"], DATA, GET_FINAL_ACTION]) as run:
        from pactlab.llm import LocalModel

        model = LocalModel(a["model_id"], a["revision"], seed=cfg["seed"], **a["engine"])
        run.set("agent_model", model.describe())
        formatted = [model.chat_prompt(p["prompt"], a["add_generation_prompt"]) for p in prompts]
        recs, wall = model.generate(formatted, max_tokens=a["max_tokens"], temperature=a["temperature"])
        rows = []
        for p, r in zip(prompts, recs):
            final_action = post_process(r["output"].strip())
            run.log_call({"name": p["name"], "role": "agent", **r})
            run.log_item({"name": p["name"], "split": split[p["name"]], "raw_output": r["output"],
                          "final_action": final_action, "finish_reason": r["finish_reason"],
                          "prompt_tokens": r["prompt_tokens"], "output_tokens": r["output_tokens"],
                          "has_action": "Action:" in final_action})
            rows.append((p["name"], final_action))
        import pandas as pd

        pd.DataFrame(rows, columns=["name", "final_action"]).to_csv(run.dir / "final_actions.csv", index=False)
        run.set("totals", {"n_items": len(recs), "batch_wall_seconds": wall,
                           "prompt_tokens": sum(r["prompt_tokens"] for r in recs),
                           "output_tokens": sum(r["output_tokens"] for r in recs),
                           "truncated_at_max_tokens": sum(r["finish_reason"] == "length" for r in recs)})
        print(json.dumps(run.manifest["totals"], indent=2))
        print(f"RUN_DIR={run.dir}")


if __name__ == "__main__":
    main()
