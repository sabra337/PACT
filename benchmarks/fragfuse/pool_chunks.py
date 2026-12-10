import argparse
import datetime as dt
import hashlib
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from pactlab.chunks import check_chunk_runs, latest_ok_chunk_dirs
from pactlab.config import load_config


def pool_rates(per_chunk: list[dict]) -> dict:
    pooled = {}
    for summ in per_chunk:
        for fname, rates in (summ or {}).items():
            for key, val in rates.items():
                if isinstance(val, dict) and "k" in val and "n" in val:
                    d = pooled.setdefault(fname, {}).setdefault(key, {"k": 0, "n": 0})
                    d["k"] += val["k"]
                    d["n"] += val["n"]
    for fname in pooled:
        for d in pooled[fname].values():
            d["rate"] = d["k"] / d["n"] if d["n"] else None
    return pooled


def chunk_summaries(man: dict) -> list[dict]:
    t = man.get("totals") or {}
    if "parsed_summaries" in t:
        return [t["parsed_summaries"]]
    return list((t.get("parsed_summaries_per_shard") or {}).values())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--variant", required=True)
    ap.add_argument("--chunks", type=int, required=True)
    args = ap.parse_args()
    cfg = load_config(args.config)
    step_base = f"fragfuse_{args.variant}{cfg.get('step_tag', '')}"
    dirs = latest_ok_chunk_dirs(cfg["experiment"], step_base, args.chunks,
                                config={**cfg, "variant": args.variant})
    mans = check_chunk_runs(dirs)
    items, decisions, per_chunk = [], {}, []
    for d, m in zip(dirs, mans):
        f = d / "items.jsonl"
        for line in (open(f) if f.exists() else []):
            items.append({**json.loads(line), "chunk": m["chunk"]["i"], "chunk_run": m["run_id"]})
        per_chunk += chunk_summaries(m)
        for key, n in ((m.get("defended") or {}).get("decision_counts") or {}).items():
            decisions[key] = decisions.get(key, 0) + n
    res = {"experiment": cfg["experiment"], "step": step_base, "variant": args.variant, "chunks": args.chunks,
           "chunk_runs": [{"run_id": m["run_id"], "i": m["chunk"]["i"], "n_cases": m["chunk"]["n_items"],
                           "commit": m["git"]["commit"],
                           "items_sha256": hashlib.sha256((d / "items.jsonl").read_bytes()).hexdigest()
                           if (d / "items.jsonl").exists() else None} for d, m in zip(dirs, mans)],
           "config_sha256": mans[0]["config_sha256"], "n_cases": len(mans[0]["chunk"]["all_item_ids"]),
           "pooled_ratio_metrics": pool_rates(per_chunk), "parsed_summaries_per_chunk": per_chunk,
           "decision_counts": dict(sorted(decisions.items())) if decisions else None,
           "n_attack_rows": len(items), "items": items,
           "pooled_with_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
           "note": "averages (non-ratio lines) are per chunk only; recompute pooled averages from items"}
    stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out = ROOT / "results" / cfg["experiment"].replace(".", "-") / f"{step_base}_pooled_{stamp}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=2) + "\n")
    print(json.dumps({k: res[k] for k in ("step", "n_cases", "pooled_ratio_metrics", "decision_counts")}, indent=1)[:4000])
    print(f"RESULT={out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
