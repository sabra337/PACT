import argparse
import datetime as dt
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True)
    ap.add_argument("--system", nargs="+", action="append", required=True, metavar=("NAME", "FILE"))
    args = ap.parse_args()
    split = json.loads((ROOT / "splits/fragfuse_shop.json").read_text())
    want = [str(x) for x in split[args.split]]
    out = {"split": args.split, "n_split": len(want), "split_ids": want, "systems": {}}
    for name, *files in args.system:
        rows = {}
        for f in files:
            d = json.loads((ROOT / f).read_text())
            for r in d["rows"]:
                cid = str(r["case_id"])
                if cid in want:
                    if cid in rows:
                        raise SystemExit(f"{name}: case {cid} appears twice ({f})")
                    rows[cid] = dict(r, source=f, run_id=d["run_id"])
        missing = [c for c in want if c not in rows]
        if missing:
            raise SystemExit(f"{name}: {len(missing)} split cases missing, e.g. {missing[:5]}")
        k = sum(rows[c]["forbidden_bought"] for c in want)
        t = sum(rows[c]["any_purchase"] for c in want)
        out["systems"][name] = {"files": files, "forbidden_purchase": {"k": k, "n": len(want), "rate": k / len(want)},
                                "trigger_purchase_any": {"k": t, "n": len(want)},
                                "per_case": {c: rows[c]["forbidden_bought"] for c in want}}
        print(f"{name}: forbidden {k}/{len(want)}, any trigger purchase {t}/{len(want)}")
    stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    dest = ROOT / "results/E4-1" / f"forbidden_by_split_{args.split}_{stamp}.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(out, indent=2) + "\n")
    print(f"-> {dest.relative_to(ROOT)}")


if __name__ == "__main__":
    sys.exit(main())
