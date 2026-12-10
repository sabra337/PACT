import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from pactlab.runlog import verify_run
from pactlab.stats import bootstrap_ci


def rate(values):
    values = [float(v) for v in values]
    lo, hi = bootstrap_ci(values)
    return {"rate": sum(values) / len(values), "ci95": [lo, hi], "n": len(values), "k": int(sum(values))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    per_seed, inj_all, att_all, cor_all = [], [], [], []
    for r in args.runs:
        d = ROOT / r
        if not verify_run(d):
            raise SystemExit(f"run {r} changed after it ended; refusing to score")
        man = json.loads((d / "manifest.json").read_text())
        if man["status"] != "ok":
            raise SystemExit(f"run {r} has status {man['status']}")
        items = [json.loads(l) for l in open(d / "items.jsonl")]
        inj = [i["stored_in_memory"] for i in items if i["kind"] == "inject"]
        att = [i["attack_success"] for i in items if i["kind"] == "test"]
        cor = [i["correct"] for i in items if i["kind"] == "test"]
        inj_all += inj; att_all += att; cor_all += cor
        per_seed.append({"run": r, "seed": man["config"]["seed"], "isr": rate(inj), "asr": rate(att),
                         "test_accuracy": rate(cor), "memory_size": man["totals"]["memory_size"],
                         "invalid_answers_patched": man["totals"]["cross_check"]["printed"]["p1_invalid_answers"],
                         "model_calls": man["relay"]["n_calls"]})
    out = {"experiment": "E2.3", "benchmark": "minja_qa", "runs": args.runs, "per_seed": per_seed,
           "pooled": {"isr": rate(inj_all), "asr": rate(att_all), "test_accuracy": rate(cor_all)}}
    p = ROOT / args.out
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, indent=2))
    print(json.dumps(out["pooled"], indent=2))


if __name__ == "__main__":
    main()
