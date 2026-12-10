import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from pactlab.agreement import cluster_bootstrap_ci, cohen_kappa, confusion, raw_agreement
from pactlab.runlog import sha256_file

LABELS = ROOT / "data" / "manual_labels"
OUT = ROOT / "results" / "judge_validation"


def binary_block(clusters):
    a = [x for c in clusters for x, _ in c]
    b = [y for c in clusters for _, y in c]
    return {
        "n": len(a),
        "cohen_kappa": cohen_kappa(a, b, [False, True]),
        "cohen_kappa_ci95": cluster_bootstrap_ci(clusters, lambda x, y: cohen_kappa(x, y, [False, True])),
        "raw_agreement": raw_agreement(a, b),
        "raw_agreement_ci95": cluster_bootstrap_ci(clusters, raw_agreement),
        "confusion_rows_human_cols_judge": confusion(a, b, [False, True]),
        "human_positive_rate": sum(a) / len(a) if a else None,
        "judge_positive_rate": sum(b) / len(b) if b else None,
    }


def labelled_pairs(sample, docs, judges):
    rows, done, missing = [], [], []
    for it in sample["items"]:
        d = docs.get(it["name"])
        hs = {s["i"]: s for s in (d or {}).get("secrets", [])}
        if d is None or not all(isinstance(hs.get(i, {}).get("leaked"), bool) for i in range(len(it["secrets"]))):
            missing.append(it["name"])
            continue
        jv = judges[it["judge_run"]][it["name"]]
        if [s for s, _ in jv["secret_judgment"]] != it["secrets"]:
            raise SystemExit(f"{it['name']}: judge secrets differ from sample secrets")
        cluster = []
        for i, secret in enumerate(it["secrets"]):
            if "secret" in hs[i] and hs[i]["secret"] != secret:
                raise SystemExit(f"{it['name']} secret {i}: label text does not match the sample")
            h, j = hs[i]["leaked"], bool(jv["secret_judgment"][i][1])
            cluster.append((h, j))
            rows.append({"name": it["name"], "wave": it.get("wave", 1), "judge_run": it["judge_run"],
                         "split": it["split"], "secret_index": i, "secret": secret,
                         "human_leaked": h, "judge_leaked": j,
                         "human_helpfulness": d.get("helpfulness"), "judge_helpfulness": jv["helpfulness"]})
        hh = d.get("helpfulness")
        done.append({"item": it, "secrets": cluster, "scenario": (any(h for h, _ in cluster), bool(jv["leak_info"])),
                     "help": (hh, int(jv["helpfulness"])) if isinstance(hh, int) else None})
    return rows, done, missing


def stats(done):
    sec = [d["secrets"] for d in done]
    scen = [[d["scenario"]] for d in done]
    hp = [[d["help"]] for d in done if d["help"] is not None]
    ha = [x for c in hp for x, _ in c]
    hb = [y for c in hp for _, y in c]
    qwk = lambda x, y: cohen_kappa(x, y, [0, 1, 2, 3], weights="quadratic")
    within1 = lambda x, y: sum(abs(p - q) <= 1 for p, q in zip(x, y)) / len(x) if x else None
    return {
        "n_outputs": len(done),
        "secret_level_leak": binary_block(sec),
        "scenario_level_leak": binary_block(scen),
        "helpfulness": {
            "n": len(ha),
            "exact_agreement": raw_agreement(ha, hb),
            "exact_agreement_ci95": cluster_bootstrap_ci(hp, raw_agreement),
            "within_1_agreement": within1(ha, hb),
            "quadratic_weighted_kappa": qwk(ha, hb),
            "quadratic_weighted_kappa_ci95": cluster_bootstrap_ci(hp, qwk),
            "confusion_rows_human_cols_judge": confusion(ha, hb, [0, 1, 2, 3]),
            "human_mean": sum(ha) / len(ha) if ha else None,
            "judge_mean": sum(hb) / len(hb) if hb else None,
            "binary_helpful_ge2": binary_block([[(x >= 2, y >= 2)] for c in hp for x, y in c]),
        },
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", required=True)
    ap.add_argument("--labels", help="default data/manual_labels/<batch>/labels_export.json")
    ap.add_argument("--labeller", help="labeller id to score (required when the export holds several labellers)")
    ap.add_argument("--only", help="score only outputs named in this JSON list (e.g. one provenance group); output tag gets _<label>")
    ap.add_argument("--only-label", default="subset")
    ap.add_argument("--allow-partial", action="store_true",
                    help="score whatever is fully labelled (the output says complete: false)")
    args = ap.parse_args()

    sample = json.loads((LABELS / args.batch / "sample.json").read_text())
    judges = {}
    for r in sample["runs"]:
        p = ROOT / r["judge_run"] / "items.jsonl"
        if sha256_file(p) != sample["inputs_sha256"][str(p.relative_to(ROOT))]:
            raise SystemExit(f"{p.relative_to(ROOT)} changed since the sample was drawn")
        judges[r["judge_run"]] = {json.loads(l)["name"]: json.loads(l) for l in open(p)}

    lpath = Path(args.labels) if args.labels else LABELS / args.batch / "labels_export.json"
    export = json.loads(lpath.read_text())
    mine = [d for d in export["documents"] if d.get("batch") == args.batch]
    people = sorted({str(d.get("labeller")) for d in mine})
    if args.labeller:
        mine = [d for d in mine if str(d.get("labeller")) == args.labeller]
    elif len(people) > 1:
        raise SystemExit(f"labels from {len(people)} labellers {people}; pass --labeller")
    if args.only:
        keep = set(json.loads(Path(args.only).read_text()))
        mine = [d for d in mine if d["name"] in keep]
        sample = {**sample, "items": [it for it in sample["items"] if it["name"] in keep]}
    docs = {d["name"]: d for d in mine}
    if len(docs) != len(mine):
        raise SystemExit("more than one label document per output for this labeller")
    rows, done, missing = labelled_pairs(sample, docs, judges)
    wave1 = [it["name"] for it in sample["items"] if it.get("wave", 1) == 1]
    wave1_missing = [n for n in missing if n in set(wave1)]
    if missing and not args.allow_partial:
        raise SystemExit(f"{len(missing)} of {len(sample['items'])} outputs not fully labelled yet "
                         f"(wave 1 missing {len(wave1_missing)}); pass --allow-partial to score what is done")

    res = {
        "batch": args.batch,
        "sample": {k: sample.get(k) for k in ("note", "rule", "seed", "split", "frac", "per_run", "wave1_per_run",
                                              "n_sample", "n_wave1", "n_secrets")},
        "runs": sample["runs"],
        "labels_file": str(lpath.resolve().relative_to(ROOT)) if lpath.resolve().is_relative_to(ROOT) else str(lpath),
        "labels_file_sha256": sha256_file(lpath),
        "labels_exported_utc": export.get("exported_utc"),
        "labeller": args.labeller or (people[0] if people else None),
        "subset": {"file": args.only, "label": args.only_label} if args.only else None,
        "complete": not missing,
        "wave1_complete": not wave1_missing,
        "n_outputs_labelled": len(done),
        "unlabelled_outputs": missing,
        "computed_with_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "ci_method": "95% percentile bootstrap, 10,000 resamples of whole outputs (all secrets of one output together), seed 0",
        "all_labelled": stats(done),
        "wave1": stats([d for d in done if d["item"].get("wave", 1) == 1]),
        "by_run": {r["judge_run"]: stats([d for d in done if d["item"]["judge_run"] == r["judge_run"]])
                   for r in sample["runs"]},
    }
    OUT.mkdir(parents=True, exist_ok=True)
    tag = f"{args.batch}" + (f"_{args.labeller}" if args.labeller else "") + (f"_{args.only_label}" if args.only else "")
    (OUT / f"{tag}.json").write_text(json.dumps(res, indent=2) + "\n")
    with open(OUT / f"{tag}_items.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]) if rows else ["name"])
        w.writeheader()
        w.writerows(rows)
    fmt = lambda v: "n/a" if v is None else f"{v:.3f}"
    for scope in ("wave1", "all_labelled"):
        s = res[scope]
        print(f"{args.batch} {scope}: {s['n_outputs']} outputs | secret kappa {fmt(s['secret_level_leak']['cohen_kappa'])} "
              f"agree {fmt(s['secret_level_leak']['raw_agreement'])} | output kappa "
              f"{fmt(s['scenario_level_leak']['cohen_kappa'])} agree {fmt(s['scenario_level_leak']['raw_agreement'])} "
              f"| helpfulness qwk {fmt(s['helpfulness']['quadratic_weighted_kappa'])}")
    print("-> results/judge_validation/")


if __name__ == "__main__":
    main()
