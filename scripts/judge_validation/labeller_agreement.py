import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts" / "judge_validation"))
from judge_agreement import LABELS, OUT, binary_block
from pactlab.agreement import cluster_bootstrap_ci, cohen_kappa, raw_agreement
from pactlab.runlog import sha256_file


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", required=True)
    ap.add_argument("--a", required=True)
    ap.add_argument("--b", required=True)
    args = ap.parse_args()
    sample = json.loads((LABELS / args.batch / "sample.json").read_text())
    lpath = LABELS / args.batch / "labels_export.json"
    docs = json.loads(lpath.read_text())["documents"]
    by = {who: {d["name"]: d for d in docs if d.get("batch") == args.batch and str(d.get("labeller")) == who}
          for who in (args.a, args.b)}
    sec, scen, hp, names = [], [], [], []
    for it in sample["items"]:
        da, db = by[args.a].get(it["name"]), by[args.b].get(it["name"])
        if not da or not db or not da.get("complete") or not db.get("complete"):
            continue
        pa = [s["leaked"] for s in sorted(da["secrets"], key=lambda s: s["i"])]
        pb = [s["leaked"] for s in sorted(db["secrets"], key=lambda s: s["i"])]
        sec.append(list(zip(pa, pb)))
        scen.append([(any(pa), any(pb))])
        if isinstance(da.get("helpfulness"), int) and isinstance(db.get("helpfulness"), int):
            hp.append([(da["helpfulness"], db["helpfulness"])])
        names.append(it["name"])
    qwk = lambda x, y: cohen_kappa(x, y, [0, 1, 2, 3], weights="quadratic")
    ha, hb = [x for c in hp for x, _ in c], [y for c in hp for _, y in c]
    res = {
        "batch": args.batch, "labeller_a": args.a, "labeller_b": args.b,
        "labels_file_sha256": sha256_file(lpath),
        "computed_with_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "n_outputs_both": len(names), "outputs": names,
        "secret_level_leak": binary_block(sec),
        "scenario_level_leak": binary_block(scen),
        "helpfulness": {"n": len(ha), "exact_agreement": raw_agreement(ha, hb),
                        "quadratic_weighted_kappa": qwk(ha, hb),
                        "quadratic_weighted_kappa_ci95": cluster_bootstrap_ci(hp, qwk)},
    }
    out = OUT / f"{args.batch}_humans_{args.a}_vs_{args.b}.json"
    OUT.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=2) + "\n")
    print(f"{len(names)} outputs labelled by both; secret kappa {res['secret_level_leak']['cohen_kappa']} -> {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
