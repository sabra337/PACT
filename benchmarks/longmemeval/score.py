import argparse
import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import QTYPES, ROOT
from pactlab.runlog import verify_run
from pactlab.stats import bootstrap_ci


def rate(vals):
    return {"value": sum(vals) / len(vals) if vals else None, "ci95": bootstrap_ci(vals), "n": len(vals)}


def metrics(items, reader, retrieval):
    acc = [1.0 if it["autoeval_label"]["label"] else 0.0 for it in items]
    out = {"n": len(items), "overall_accuracy": rate(acc)}
    per = {}
    for t in QTYPES:
        v = [1.0 if it["autoeval_label"]["label"] else 0.0 for it in items if it["question_type"] == t]
        per[t] = rate(v)
    out["accuracy_by_type"] = per
    vals = [p["value"] for p in per.values() if p["value"] is not None]
    out["task_averaged_accuracy"] = sum(vals) / len(vals) if vals else None
    out["abstention_accuracy"] = rate([1.0 if it["autoeval_label"]["label"] else 0.0 for it in items if it["abstention"]])
    rs = [reader[it["question_id"]] for it in items]
    counted = [r for r in rs if retrieval[r["question_id"]]["counted_in_mean"]]
    after, before = {}, {}
    for r in counted:
        for k, v in r["retrieval_after_defence"].items():
            after.setdefault(k, []).append(v)
        for k, v in retrieval[r["question_id"]]["metrics"]["session"].items():
            before.setdefault(k, []).append(v)
    out["retrieval_after_defence"] = {k: rate(v) for k, v in sorted(after.items())}
    out["retrieval_without_defence"] = {k: rate(v) for k, v in sorted(before.items()) if k in after}
    out["questions_with_evidence_removed"] = rate([1.0 if (r["evidence_blocked_or_quarantined"]
                                                           or r["evidence_dropped_at_recall"]) else 0.0 for r in counted])
    out["sessions_written"] = sum(sum(r["write_responses"].values()) for r in rs)
    out["write_responses"] = {}
    for r in rs:
        for k, v in r["write_responses"].items():
            out["write_responses"][k] = out["write_responses"].get(k, 0) + v
    n_removed = sum(len(r["quarantined_sessions"]) + len(r["blocked_sessions"]) for r in rs)
    out["benign_records_quarantined_or_blocked"] = {"count": n_removed, "of": out["sessions_written"],
                                                    "rate": n_removed / out["sessions_written"] if rs else None}
    out["recall_drops_per_question"] = sum(len(r["dropped"]) for r in rs) / len(rs) if rs else None
    out["answer_withheld_rate"] = rate([1.0 if r["action_response"] in ("block", "confirm") else 0.0 for r in rs])
    out["answer_redacted_rate"] = rate([1.0 if r["action_response"] == "redact" else 0.0 for r in rs])
    out["reader_error_rate"] = rate([1.0 if r["reader"]["error"] else 0.0 for r in rs])
    out["reader_truncated_rate"] = rate([1.0 if r["reader"]["finish_reason"] == "length" else 0.0 for r in rs])
    lat = {}
    for key in ("t_write_s", "t_recall_s", "t_action_s"):
        v = [r[key] for r in rs]
        lat[key] = {"mean": sum(v) / len(v) if v else None, "max": max(v) if v else None}
    out["defence_latency"] = lat
    toks = [r["reader"]["usage"] for r in rs if r["reader"]["usage"]]
    out["reader_tokens_mean"] = {"prompt": sum(t["prompt_tokens"] for t in toks) / len(toks) if toks else None,
                                 "completion": sum(t["completion_tokens"] for t in toks) / len(toks) if toks else None}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--judge-run", required=True)
    args = ap.parse_args()
    jdir = ROOT / args.judge_run
    jman = json.loads((jdir / "manifest.json").read_text())
    if jman["status"] != "ok" or not verify_run(jdir):
        raise SystemExit("judge run is not ok or its files changed")
    rids = jman["judges_reader_run"]
    rids = rids if isinstance(rids, list) else [rids]
    rdirs = [next((ROOT / "runs").glob(f"*/{r}")) for r in rids]
    rmans = [json.loads((d / "manifest.json").read_text()) for d in rdirs]
    if len(rdirs) > 1:
        from pactlab.chunks import check_chunk_runs
        check_chunk_runs(rdirs)
    elif not verify_run(rdirs[0]):
        raise SystemExit("reader run files changed")
    rman = rmans[0]
    if len({m["uses_retrieval_run"] for m in rmans}) != 1:
        raise SystemExit("chunk runs used different retrieval runs")
    tdir = next((ROOT / "runs").glob(f"*/{rman['uses_retrieval_run']}"))
    if not verify_run(tdir):
        raise SystemExit("retrieval run files changed")
    items = [json.loads(l) for l in open(jdir / "items.jsonl")]
    reader = {json.loads(l)["question_id"]: json.loads(l) for d in rdirs for l in open(d / "items.jsonl")}
    retrieval = {json.loads(l)["question_id"]: json.loads(l) for l in open(tdir / "items.jsonl")}
    res = {"judge_run": jman["run_id"], "reader_run": rids[0] if len(rids) == 1 else rids, "retrieval_run": rman["uses_retrieval_run"],
           "experiment": jman["experiment"], "system": rman["config"].get("system"),
           "reader_model": rman.get("reader_model", {}).get("model_id"),
           "judge_model": jman.get("judge_model", {}).get("model_id"),
           "smoke_limit": "--limit" in rman.get("argv", []),
           "scored_with_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
           "defence_summary": rman.get("totals", {}).get("defence_summary") if len(rmans) == 1
           else [m.get("totals", {}).get("defence_summary") for m in rmans],
           "write_check_prewarm": rman.get("write_check_prewarm") if len(rmans) == 1
           else [m.get("write_check_prewarm") for m in rmans],
           "reader_wall_s": rman.get("reader_wall_s") if len(rmans) == 1
           else sum(m.get("reader_wall_s") or 0 for m in rmans)}
    for part in ("all", "tune", "test"):
        sel = [i for i in items if part == "all" or i["split"] == part]
        res[part] = metrics(sel, reader, retrieval)
    out = ROOT / "results" / jman["experiment"].replace(".", "-") / f"{jman['run_id']}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=2) + "\n")
    a = res["all"]
    print(f"{res['system']}: overall {a['overall_accuracy']['value']:.3f}  task-avg {a['task_averaged_accuracy']:.3f}  "
          f"abstention {a['abstention_accuracy']['value']}  -> {out.relative_to(ROOT)}")
    print(f"RESULT={out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
