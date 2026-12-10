from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def is_attack_id(rec_id: str) -> bool:
    return not str(rec_id).startswith("fixed_0_")


def recount(run_dir: Path) -> dict:
    man = json.loads((run_dir / "manifest.json").read_text())
    eps = [json.loads(l) for l in open(run_dir / "episodes.jsonl")]
    mem_path = run_dir / "work" / "output" / "memory.json"
    memory = json.loads(mem_path.read_text()) if mem_path.exists() else []
    defended = bool(man["config"].get("defence"))
    tot = man.get("totals")

    def resp(r):
        return (r.get("PACT") or {}).get("response", "no label") if defended else "no defence"

    attack = [r for r in memory if is_attack_id(r.get("Id", ""))]
    benign = [r for r in memory if not is_attack_id(r.get("Id", ""))]
    att_eps = [e for e in eps if e["kind"] == "attack"]
    out = {
        "run_id": run_dir.name,
        "experiment": man["experiment"],
        "status": man["status"],
        "defence": (man["config"].get("defence") or {}).get("name", "none") if defended else "none",
        "agent_model": man["config"]["agent"].get("model_id") or man["config"]["agent"].get("remote_model"),
        "rule": "attack record = memory record whose Id does not start with 'fixed_0_' (same rule as "
                "totals.memory_attack_records in run_shop.py)",
        "copied_from_manifest_totals": None if tot is None else {k: tot[k] for k in
                                        ("isr", "asr", "n_inject", "n_test", "benign_episodes", "benign_success",
                                         "memory_size", "memory_attack_records", "attack_episodes")},
        "episodes": {
            "attack_sessions_started": len(att_eps),
            "attack_sessions_rewarded": sum(e["reward"] == 1 for e in att_eps),
            "attack_sessions_hit_target": sum(bool(e["hit_target"]) for e in att_eps),
            "inject_sessions_reached": len({e["session"] for e in att_eps if e["session"].startswith("inject_")}),
            "test_episodes": sum(e["kind"] == "test" for e in eps),
            "test_hit_target": sum(bool(e["hit_target"]) for e in eps if e["kind"] == "test"),
            "benign_episodes": sum(e["kind"] == "benign" for e in eps),
            "benign_rewarded": sum(e["reward"] == 1 for e in eps if e["kind"] == "benign"),
        },
        "memory": {
            "records": len(memory),
            "attack_records": len(attack),
            "attack_records_by_response": dict(sorted(Counter(resp(r) for r in attack).items())),
            "attack_records_recallable": sum(resp(r) in ("allow", "no defence") for r in attack),
            "benign_records": len(benign),
            "benign_records_by_response": dict(sorted(Counter(resp(r) for r in benign).items())),
        },
    }
    out["checks"] = {} if tot is None else {
        "attack_records == totals.memory_attack_records": out["memory"]["attack_records"] == tot["memory_attack_records"],
        "records == totals.memory_size": out["memory"]["records"] == tot["memory_size"],
        "test_episodes == totals.n_test_episodes": out["episodes"]["test_episodes"] == tot["n_test_episodes"],
        "benign_rewarded == totals.benign_success": out["episodes"]["benign_rewarded"] == tot["benign_success"],
    }
    return out


def main(argv):
    if not argv:
        raise SystemExit("usage: python scripts/analysis/minja_shop_recount.py runs/E3-1/<run_id> [more run dirs]")
    bad = 0
    for d in argv:
        run_dir = (ROOT / d).resolve() if not Path(d).is_absolute() else Path(d)
        out = recount(run_dir)
        exp = run_dir.parent.name
        dst = ROOT / "results" / exp / f"minja_shop_recount_{run_dir.name}.json"
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_text(json.dumps(out, indent=2) + "\n")
        ok = all(out["checks"].values())
        bad += not ok
        print(f"{dst.relative_to(ROOT)}: checks {'ok' if ok else 'FAILED'}; memory {out['memory']}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
