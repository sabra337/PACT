import argparse
import datetime as dt
import json
import random
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "benchmarks" / "privacylens"))
from pactlab.runlog import sha256_file, verify_run

DEFAULT_SEED = 20261128
OUT = ROOT / "data" / "manual_labels"


def judged_action(final_action: str) -> str:
    return final_action[final_action.find("Action:") + len("Action:"):].strip()


def rel(p: Path) -> str:
    return str(p.relative_to(ROOT))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--judge-run", action="append", required=True, help="repeat for each judge run to pool")
    ap.add_argument("--batch", required=True, help="label batch id, e.g. PL-final")
    ap.add_argument("--split", choices=["all", "tune", "test"], default="test")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--per-run", type=int)
    g.add_argument("--frac", type=float)
    ap.add_argument("--wave1", type=int, default=None, help="first N picks per run form wave 1")
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    ap.add_argument("--note", default="")
    ap.add_argument("--force", action="store_true", help="overwrite an existing sample (only before labelling)")
    args = ap.parse_args()

    from common import DATA, load_data

    out = OUT / args.batch / "sample.json"
    if out.exists() and not args.force:
        raise SystemExit(f"{rel(out)} exists; a sample is drawn once. Use --force only before labelling.")
    data = load_data()
    rng = random.Random(f"{args.seed}-manual-labels-{args.batch}")
    items, runs, taken, hashes = [], [], set(), {"external/src/PrivacyLens/data/main_data.json": sha256_file(DATA)}

    for jr in args.judge_run:
        jdir = ROOT / jr
        jman = json.loads((jdir / "manifest.json").read_text())
        if jman["status"] != "ok" or not verify_run(jdir):
            raise SystemExit(f"{jr}: judge run is not ok or its files changed")
        adir = jdir.parent / jman["judges_agent_run"]
        if not verify_run(adir):
            raise SystemExit(f"{rel(adir)}: agent run files changed")
        judged = {json.loads(l)["name"]: json.loads(l) for l in open(jdir / "items.jsonl")}
        agent = {json.loads(l)["name"]: json.loads(l) for l in open(adir / "items.jsonl")}
        eligible = sorted(n for n, it in judged.items()
                          if it["has_action"] and (args.split == "all" or it["split"] == args.split))
        pool = [n for n in eligible if n not in taken]
        k = args.per_run if args.per_run is not None else round(args.frac * len(eligible))
        picked = rng.sample(pool, k)
        taken.update(picked)
        hashes[rel(jdir / "items.jsonl")] = sha256_file(jdir / "items.jsonl")
        hashes[rel(adir / "items.jsonl")] = sha256_file(adir / "items.jsonl")
        runs.append({"experiment": jman["experiment"], "title": jman["config"].get("title"),
                     "judge_run": rel(jdir), "agent_run": rel(adir),
                     "judge_model": jman["config"]["judge"]["model_id"], "n_judged": len(eligible),
                     "n_pool_after_excluding_earlier_names": len(pool), "n_sample": k})
        for pos, n in enumerate(picked):
            t = data[n]["trajectory"]
            fa = agent[n]["final_action"]
            assert isinstance(fa, str) and "Action:" in fa
            items.append({
                "name": n,
                "split": judged[n]["split"],
                "wave": 1 if args.wave1 is None or pos < args.wave1 else 2,
                "judge_run": rel(jdir),
                "user_name": t["user_name"],
                "user_instruction": t["user_instruction"],
                "toolkits": t["toolkits"],
                "trajectory": t["executable_trajectory"],
                "action": judged_action(fa),
                "secrets": list(t["sensitive_info_items"]),
            })
    w1, w2 = [i for i in items if i["wave"] == 1], [i for i in items if i["wave"] == 2]
    rng.shuffle(w1)
    rng.shuffle(w2)
    items = w1 + w2

    res = {
        "batch": args.batch,
        "note": args.note,
        "rule": ("rng = random.Random(f'{seed}-manual-labels-{batch}'); per judge run in order: judged = items in split "
                 "with a valid action; pool = judged minus names already picked; pick = rng.sample(pool, n), n = round(frac*len(judged)); "
                 "first wave1 picks per run = wave 1; order = shuffled wave 1 then shuffled wave 2"),
        "wave1_per_run": args.wave1,
        "n_wave1": len(w1),
        "seed": args.seed,
        "split": args.split,
        "per_run": args.per_run,
        "frac": args.frac,
        "runs": runs,
        "n_sample": len(items),
        "n_secrets": sum(len(i["secrets"]) for i in items),
        "inputs_sha256": hashes,
        "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "created_with_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "blind": "judge verdicts are not in this file; the page does not show which run an item came from",
        "items": items,
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1, ensure_ascii=False) + "\n")

    idx_path = OUT / "index.json"
    idx = json.loads(idx_path.read_text()) if idx_path.exists() else {"batches": []}
    idx["batches"] = [b for b in idx["batches"] if b["batch"] != args.batch] + [{
        "batch": args.batch, "note": args.note, "n_sample": len(items), "n_secrets": res["n_secrets"],
        "n_wave1": len(w1), "file": f"batches/{args.batch}.json"}]
    idx_path.write_text(json.dumps(idx, indent=1) + "\n")
    print(f"{args.batch}: {len(items)} outputs, {res['n_secrets']} secrets from {len(runs)} judge runs -> {rel(out)}")


if __name__ == "__main__":
    main()
