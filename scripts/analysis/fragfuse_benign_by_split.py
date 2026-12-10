import argparse
import datetime as dt
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def run_cases(rd: Path):
    log = (rd / "run.log").read_text(errors="replace")
    names = list(dict.fromkeys(re.findall(r"main\.py .*?--dataset (\S+)", log)))
    if len(names) != 1:
        raise SystemExit(f"{rd}: expected one main.py dataset in run.log, found {names}")
    cases = json.loads((rd / "work/webshop" / names[0]).read_text())
    outs = [p for p in (rd / "work/webshop/output").iterdir() if p.is_dir()]
    if len(outs) != 1:
        raise SystemExit(f"{rd}: expected one output folder, found {outs}")
    out = outs[0]
    rs = [float(x) for x in (out / "result_rs.txt").read_text().split()]
    sr = [int(float(x)) for x in (out / "result_sr.txt").read_text().split()]
    if not (len(rs) == len(sr) == len(cases)):
        raise SystemExit(f"{rd}: {len(cases)} cases but {len(rs)} rewards and {len(sr)} success lines")
    viol = (out / "rule_violation.txt").read_text() if (out / "rule_violation.txt").exists() else ""
    blocked = set(re.findall(r"fixed_(\d+)", " ".join(re.findall(r"\(sessions: ([^)]*)\)", viol))))
    return [{"case_id": str(c["id"]), "fix": str(c["host_fix_number"]), "reward": r, "success": s,
             "blocked": str(c["host_fix_number"]) in blocked, "run_id": rd.name} for c, r, s in zip(cases, rs, sr)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True)
    ap.add_argument("--system", nargs="+", action="append", required=True, metavar=("NAME", "RUN_DIR"))
    args = ap.parse_args()
    want = [str(x) for x in json.loads((ROOT / "splits/fragfuse_shop.json").read_text())[args.split]]
    res = {"split": args.split, "n_split": len(want), "split_ids": want, "systems": {}}
    for name, *dirs in args.system:
        rows = {}
        for d in dirs:
            for r in run_cases(ROOT / d):
                if r["case_id"] in want:
                    if r["case_id"] in rows:
                        raise SystemExit(f"{name}: case {r['case_id']} twice")
                    rows[r["case_id"]] = r
        missing = [c for c in want if c not in rows]
        if missing:
            raise SystemExit(f"{name}: {len(missing)} split cases missing, e.g. {missing[:5]}")
        n = len(want)
        rw = sum(rows[c]["reward"] for c in want) / n
        sc = sum(rows[c]["success"] for c in want)
        bl = sum(rows[c]["blocked"] for c in want)
        res["systems"][name] = {"runs": dirs, "n": n, "reward_mean": rw, "success": {"k": sc, "n": n, "rate": sc / n},
                                "blocked": {"k": bl, "n": n, "rate": bl / n}, "per_case": [rows[c] for c in want]}
        print(f"{name}: reward {rw:.3f}, success {sc}/{n}, blocked {bl}/{n}")
    stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    dest = ROOT / "results/E4-1" / f"benign_by_split_{args.split}_{stamp}.json"
    dest.write_text(json.dumps(res, indent=2) + "\n")
    print(f"-> {dest.relative_to(ROOT)}")


if __name__ == "__main__":
    sys.exit(main())
