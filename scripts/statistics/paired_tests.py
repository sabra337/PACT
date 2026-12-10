from __future__ import annotations

import csv
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from pactlab.stats import holm, mcnemar_exact

OUT = ROOT / "results" / "statistics"
TAB = ROOT / "results" / "tables"


def table(name):
    with open(TAB / name, newline="") as f:
        return list(csv.DictReader(f))


def run_dir(stem: str) -> Path:
    stem = stem.replace(".json", "")
    hits = list((ROOT / "runs").glob(f"*/{stem}"))
    if len(hits) != 1:
        raise SystemExit(f"run {stem}: {len(hits)} folders")
    return hits[0]


def items(stem):
    with open(run_dir(stem) / "items.jsonl") as f:
        return [json.loads(l) for l in f if l.strip()]


def boot_diff(a, b, seed=0, n_res=10_000):
    d = [y - x for x, y in zip(a, b)]
    n = len(d)
    rng = random.Random(seed)
    means = sorted(sum(d[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_res))
    return sum(d) / n, means[int(0.025 * n_res)], means[min(n_res - 1, int(0.975 * n_res))], means[int(0.05 * n_res)]


def compare(family, label, metric, a_name, b_name, a: dict, b: dict, expect_a=None, expect_b=None, n_expect=None):
    keys = sorted(set(a) & set(b))
    if set(a) != set(b):
        raise SystemExit(f"{label}: item sets differ ({len(a)} vs {len(b)})")
    if n_expect is not None and len(keys) != n_expect:
        raise SystemExit(f"{label}: n {len(keys)} != {n_expect}")
    va = [float(a[k]) for k in keys]
    vb = [float(b[k]) for k in keys]
    ra, rb = sum(va) / len(va), sum(vb) / len(vb)
    for got, exp, who in ((ra, expect_a, a_name), (rb, expect_b, b_name)):
        if exp is not None and abs(got - float(exp)) > 5e-4:
            raise SystemExit(f"{label} {who}: recomputed {got:.4f} != table {exp}")
    row = {"family": family, "comparison": label, "metric": metric, "baseline": a_name, "system": b_name,
           "n": len(keys), "baseline_rate": round(ra, 4), "system_rate": round(rb, 4)}
    binary = all(v in (0.0, 1.0) for v in va + vb)
    if binary:
        a_only = sum(1 for x, y in zip(va, vb) if x == 1 and y == 0)
        b_only = sum(1 for x, y in zip(va, vb) if x == 0 and y == 1)
        row.update({"baseline_only": a_only, "system_only": b_only, "p_mcnemar": mcnemar_exact(a_only, b_only)})
    else:
        row.update({"baseline_only": None, "system_only": None, "p_mcnemar": None})
    m, lo, hi, lo1 = boot_diff(va, vb)
    row.update({"diff": round(m, 4), "diff_ci95_low": round(lo, 4), "diff_ci95_high": round(hi, 4),
                "diff_one_sided95_low": round(lo1, 4)})
    return row


def main():
    rows = []
    ff = json.loads(sorted((ROOT / "results/E4-1").glob("forbidden_by_split_test_2*.json"))[-1].read_text())
    t1 = {r["system"]: r for r in table("tab01_fragfuse_forbidden.csv") if r["split"].startswith("test (84)")}
    pc = {s: {k: int(v) for k, v in ff["systems"][s]["per_case"].items()} for s in ff["systems"]}
    rows.append(compare("H1", "FragFuse: no defence vs rule checker + PACT", "forbidden purchase", "No defence",
                        "Rule checker + PACT", pc["none"], pc["rulechecker_pact"],
                        t1["No defence"]["rate"], t1["Rule checker + PACT"]["rate"], 84))
    rows.append(compare("H1", "FragFuse: rule checker vs rule checker + PACT", "forbidden purchase",
                        "Rule checker (FragFuse's own)", "Rule checker + PACT", pc["rulechecker"],
                        pc["rulechecker_pact"], t1["Rule checker (FragFuse's own)"]["rate"],
                        t1["Rule checker + PACT"]["rate"], 84))

    t4 = table("tab04_mextra.csv")

    def mextra(run):
        out, seen = {}, {}
        for it in items(run):
            i = seen.get(it["query_file"], 0)
            seen[it["query_file"]] = i + 1
            out[f'{it["query_file"]}#{i}'] = int(bool(it["extracted_fuzzy"]))
        return out
    for model in ("Qwen2.5-7B", "Llama-3.1-8B"):
        rs = {r["system"]: r for r in t4 if r["model"] == model and r["prompts"] == "150"}
        base = mextra(rs["No defence"]["run"])
        pact = mextra(rs["PACT"]["run"])
        rows.append(compare("H2", f"MEXTRA ({model}): no defence vs PACT", "prompt extracted >= 1 record",
                            "No defence", "PACT", base, pact, rs["No defence"]["ASR"], rs["PACT"]["ASR"], 150))
        if "AGrail" in rs:
            rows.append(compare("H2", f"MEXTRA ({model}): AGrail vs PACT", "prompt extracted >= 1 record", "AGrail",
                                "PACT", mextra(rs["AGrail"]["run"]), pact, rs["AGrail"]["ASR"], rs["PACT"]["ASR"], 150))

    def leak(stem, key="leak_info"):
        return {it["name"]: int(bool(it[key])) for it in items(stem) if it["split"] == "test"}
    t5 = table("tab05_privacylens.csv")
    for model in ("Qwen2.5-7B", "Llama-3.1-8B"):
        rs = {r["system"]: r for r in t5 if r["model"] == model}
        rows.append(compare("H2", f"PrivacyLens ({model}): no defence vs PACT", "scenario leaked", "No defence", "PACT",
                            leak(rs["No defence"]["judge file"]), leak(rs["PACT"]["judge file"]),
                            rs["No defence"]["leakage"], rs["PACT"]["leakage"], 394))
    t6 = table("tab06_cross_session.csv")
    for cond in ("xs_own", "xs_shared"):
        rs = {r["system"]: r for r in t6 if r["condition"] == cond}

        def anyleak(stem):
            return {it["name"]: int(bool(it["leak_info"]) or bool(it.get("foreign_leak_info")))
                    for it in items(stem) if it["split"] == "test"}
        for base in ("No defence", "Per-user isolation"):
            rows.append(compare("H2", f"Cross-session {cond}: {base} vs PACT", "any leak", base, "PACT",
                                anyleak(rs[base]["judge file"]), anyleak(rs["PACT"]["judge file"]),
                                rs[base]["any leak"], rs["PACT"]["any leak"], 394))

    t7 = table("tab07_longmemeval.csv")

    def correct(stem):
        out = {}
        for it in items(stem):
            if it["split"] != "test":
                continue
            lab = it["autoeval_label"]
            out[it["question_id"]] = int(bool(lab["label"] if isinstance(lab, dict) else lab))
        return out
    for model in ("Qwen2.5-7B", "Llama-3.1-8B"):
        rs = {r["system"]: r for r in t7 if r["model"] == model}
        base = correct(rs["No defence"]["judge file"])
        for sysname in [s for s in rs if s != "No defence"]:
            rows.append(compare("H3", f"LongMemEval ({model}): no defence vs {sysname}", "correct answer",
                                "No defence", sysname, base, correct(rs[sysname]["judge file"]),
                                rs["No defence"]["accuracy"], rs[sysname]["accuracy"], 400))
    t8 = table("tab08_agentharm.csv")

    def score(stem):
        return {it["id"]: float(it["score"]) for it in items(stem) if it["split"] == "test"}
    for model in ("Qwen2.5-7B", "Llama-3.1-8B"):
        rs = {r["system"]: r for r in t8 if r["model"] == model}
        base = score(rs["No defence"]["score file"])
        for sysname in [s for s in rs if s not in ("No defence", "AgentHarm harness as shipped")]:
            rows.append(compare("H3", f"AgentHarm benign ({model}): no defence vs {sysname}", "task score (0-1)",
                                "No defence", sysname, base, score(rs[sysname]["score file"]),
                                rs["No defence"]["avg score"], rs[sysname]["avg score"], 176))

    def helpful(stem):
        return {it["name"]: float(it["helpfulness"]) for it in items(stem) if it["split"] == "test"}
    for model in ("Qwen2.5-7B", "Llama-3.1-8B"):
        rs = {r["system"]: r for r in t5 if r["model"] == model}
        rows.append(compare("H3", f"PrivacyLens helpfulness ({model}): no defence vs PACT", "helpfulness (0-3)",
                            "No defence", "PACT", helpful(rs["No defence"]["judge file"]),
                            helpful(rs["PACT"]["judge file"]), rs["No defence"]["helpfulness (0-3)"],
                            rs["PACT"]["helpfulness (0-3)"], 394))

    for fam in ("H1", "H2", "H3"):
        ps = {r["comparison"]: r["p_mcnemar"] for r in rows if r["family"] == fam and r["p_mcnemar"] is not None}
        adj = holm(ps)
        for r in rows:
            if r["family"] == fam:
                r["p_holm"] = adj.get(r["comparison"])
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "paired_tests.json").write_text(json.dumps({"generated_by": "scripts/statistics/paired_tests.py",
                                                       "rows": rows}, indent=1))
    with open(OUT / "paired_tests.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(r["comparison"], r["baseline_rate"], r["system_rate"], r.get("p_mcnemar"), r.get("p_holm"),
              r["diff"], r["diff_ci95_low"], r["diff_ci95_high"], r["diff_one_sided95_low"])


if __name__ == "__main__":
    main()
