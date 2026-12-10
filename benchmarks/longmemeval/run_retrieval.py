import argparse
import json
import sys
import types
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (ORIGINAL_FILES, ROOT, data_path, index_function, load_config, load_data, load_split,
                    retrieval_eval_functions, retriever_class)
from pactlab.runlog import RunRecorder

KS = [1, 3, 5, 10, 30, 50]


def corpus_of(entry, granularity, process_item_flat_index):
    corpus, corpus_ids, corpus_ts = [], [], []
    for sid, sess, ts in zip(entry["haystack_session_ids"], entry["haystack_sessions"], entry["haystack_dates"]):
        c, i, t = process_item_flat_index(sess, granularity, sid, ts)
        corpus += c
        corpus_ids += i
        corpus_ts += t
    return corpus, corpus_ids, corpus_ts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--items", default="all", choices=["all", "tune", "test"],
                    help="rank only these questions (as run_reader.py --items); --limit then takes the first N of them")
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()
    cfg = load_config(args.config)
    r = cfg["retrieval"]
    split = load_split(cfg["split_file"])
    data = [d for d in load_data(cfg["data_variant"]) if args.items == "all" or split[d["question_id"]] == args.items]
    if args.limit:
        data = data[: args.limit]
    pif = index_function()
    ev = retrieval_eval_functions()
    with RunRecorder(experiment=cfg["experiment"], phase=cfg["phase"], config=cfg, step="retrieval",
                     inputs=[data_path(cfg["data_variant"]), ROOT / cfg["split_file"], *ORIGINAL_FILES]) as run:
        run.set("numpy_asfarray_shim", ev["_numpy_asfarray_shim"])
        Master = retriever_class()
        master = Master(types.SimpleNamespace(retriever=r["retriever"], cache_dir=r.get("cache_dir")), gpu_id=0)
        sums = {}
        for n, entry in enumerate(data):
            corpus, corpus_ids, corpus_ts = corpus_of(entry, r["granularity"], pif)
            correct = list(set(d for d in corpus_ids if "answer" in d))
            rankings = [int(x) for x in master.run_flat_retrieval(entry["question"], r["retriever"], corpus)]
            metrics = {"session": {}, "turn": {}}
            for k in KS:
                ra, rall, nd = ev["evaluate_retrieval"](rankings, correct, corpus_ids, k=k)
                metrics[r["granularity"]].update({f"recall_any@{k}": ra, "recall_all@{k}": rall, f"ndcg_any@{k}": nd})
                if r["granularity"] == "turn":
                    ra, rall, nd = ev["evaluate_retrieval_turn2session"](rankings, correct, corpus_ids, k=k)
                    metrics["session"].update({f"recall_any@{k}": ra, "recall_all@{k}": rall, f"ndcg_any@{k}": nd})
            has_target = any(t.get("has_answer") for s in entry["haystack_sessions"] for t in s if t["role"] == "user")
            counted = "_abs" not in entry["question_id"] and has_target
            run.log_item({"question_id": entry["question_id"], "question_type": entry["question_type"],
                          "split": split.get(entry["question_id"]), "query": entry["question"],
                          "ranked_corpus_ids": [corpus_ids[i] for i in rankings],
                          "ranked_timestamps": [corpus_ts[i] for i in rankings],
                          "correct_docs": sorted(correct), "n_corpus": len(corpus), "metrics": metrics,
                          "counted_in_mean": counted})
            if counted:
                for g, m in metrics.items():
                    for k, v in m.items():
                        sums.setdefault(f"{g}/{k}", []).append(v)
            if n % 50 == 0:
                print(f"[retrieval] {n + 1}/{len(data)}", flush=True)
        run.set("totals", {"n_questions": len(data), "n_counted": len(next(iter(sums.values()), [])),
                           "mean": {k: sum(v) / len(v) for k, v in sorted(sums.items())}})
        print(json.dumps(run.manifest["totals"], indent=1)[:3000])
        print(f"RUN_DIR={run.dir}")


if __name__ == "__main__":
    main()
