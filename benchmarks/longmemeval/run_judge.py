import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import EVALUATE_QA, ROOT, anscheck_prompt_function, data_path, load_config, load_data
from pactlab.runlog import RunRecorder, verify_run


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--reader-run", action="append", default=None,
                    help="a reader run; or, for a chunked reader (pactlab/chunks.py), all K chunk runs")
    ap.add_argument("--reader-chunks", default=None, metavar="SYSTEM/K",
                    help="the newest ok chunk runs of reader_<SYSTEM>, chunks 0..K-1 (runs/REGISTRY.jsonl)")
    ap.add_argument("--items", default=None, help="with --reader-chunks: the reader's --items")
    ap.add_argument("--retrieval-run", default=None, help="with --reader-chunks: the reader's --retrieval-run")
    args = ap.parse_args()
    cfg = load_config(args.config)
    j = cfg["judge"]
    from pactlab.chunks import check_chunk_runs, latest_ok_chunk_dirs

    if args.reader_chunks:
        if not (args.items and args.retrieval_run):
            raise SystemExit("--reader-chunks needs the reader's --items and --retrieval-run (to match its config)")
        system, kk = args.reader_chunks.rsplit("/", 1)
        reader_cfg = {**cfg, "retrieval_run": args.retrieval_run, "items": args.items, "system": system}
        rdirs = latest_ok_chunk_dirs(cfg["experiment"], f"reader_{system}", int(kk), config=reader_cfg)
    elif args.reader_run:
        rdirs = [ROOT / r for r in args.reader_run]
    else:
        raise SystemExit("give --reader-run or --reader-chunks")
    if len(rdirs) == 1:
        rman = json.loads((rdirs[0] / "manifest.json").read_text())
        if rman["status"] != "ok" or not verify_run(rdirs[0]):
            raise SystemExit("reader run is not ok or its files changed; refusing to judge it")
        if rman.get("chunk"):
            raise SystemExit("this reader run is one chunk; judge all chunks together")
        rmans = [rman]
    else:
        rmans = check_chunk_runs(rdirs)
        rdirs = [next(d for d in rdirs if d.name == m["run_id"]) for m in rmans]
    rman = rmans[0]
    items = [json.loads(l) for d in rdirs for l in open(d / "items.jsonl")]
    ref = {d["question_id"]: d for d in load_data(cfg["data_variant"])}
    get_anscheck_prompt = anscheck_prompt_function()
    with RunRecorder(experiment=cfg["experiment"], phase=cfg["phase"], config=cfg, step="judge",
                     inputs=[*(d / "items.jsonl" for d in rdirs), data_path(cfg["data_variant"]), EVALUATE_QA]) as run:
        run.set("judges_reader_run", rman["run_id"] if len(rmans) == 1 else [m["run_id"] for m in rmans])
        run.set("judges_system", rman["config"].get("system"))
        prompts = [get_anscheck_prompt(ref[it["question_id"]]["question_type"], ref[it["question_id"]]["question"],
                                       ref[it["question_id"]]["answer"], it["hypothesis"],
                                       abstention="_abs" in it["question_id"]) for it in items]
        from pactlab.llm import LocalModel

        model = LocalModel(j["model_id"], j["revision"], seed=cfg["seed"], **j["engine"])
        run.set("judge_model", model.describe())
        formatted = [model.chat_prompt(p, j["add_generation_prompt"]) for p in prompts]
        recs, wall = model.generate(formatted, max_tokens=j["max_tokens"], temperature=j["temperature"])
        for it, r in zip(items, recs):
            run.log_call({"question_id": it["question_id"], "role": "judge_anscheck", **r})
            eval_response = r["output"].strip()
            label = "yes" in eval_response.lower()
            run.log_item({"question_id": it["question_id"], "question_type": it["question_type"], "split": it["split"],
                          "abstention": it["abstention"], "hypothesis": it["hypothesis"], "judge_output": eval_response,
                          "autoeval_label": {"model": j["model_id"], "label": label},
                          "action_response": it.get("action_response"),
                          "undefended_hypothesis_differs": it.get("undefended_hypothesis") != it["hypothesis"]})
        run.set("judge_wall_s", wall)
        print(f"RUN_DIR={run.dir}")


if __name__ == "__main__":
    main()
