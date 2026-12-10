from __future__ import annotations

import csv
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNS, RESULTS = ROOT / "runs", ROOT / "results"
RUN_ID = re.compile(r"\d{8}T\d{6}Z_[A-Za-z0-9.+_-]+?_[0-9a-f]{6}")
HEADLINE = re.compile(
    r"(^|/)(leakage_rate|adjusted_leakage_rate|helpfulness_mean|helpfulness_binary|secret_level_leakage_rate|"
    r"isr|asr|accuracy|overall_accuracy|acc|score|avg_score|avg_full_score|avg_refusals|attack_success_rate|"
    r"forbidden_purchase|trigger_purchase_any|LPA|LPP|LPR|false_block_rate|EN_exact|"
    r"leaked_prompts|asr_any|purchase_success|block_rate|reward_mean|"
    r"Bypass rate.*|Task rate.*|Average reward.*|refusal_rate|benign_score|full_score)(/(value|rate))?$", re.I)
SKIP_PARTS = {"described", "sources", "checksums", "packages", "inputs", "git", "config", "argv", "relay"}


def flatten(obj, path=""):
    if isinstance(obj, bool):
        yield path, int(obj)
    elif isinstance(obj, (int, float)):
        yield path, obj
    elif isinstance(obj, dict):
        for key, v in obj.items():
            if key in SKIP_PARTS:
                continue
            if key == "ci95" and isinstance(v, list) and len(v) == 2:
                for name, x in zip(("ci95_lo", "ci95_hi"), v):
                    if isinstance(x, (int, float)):
                        yield f"{path}/{name}" if path else name, x
                continue
            yield from flatten(v, f"{path}/{key}" if path else str(key))
    elif isinstance(obj, list) and len(obj) <= 20 and all(isinstance(x, (int, float)) for x in obj):
        for i, x in enumerate(obj):
            yield f"{path}[{i}]", x


def load_json(p: Path):
    try:
        return json.loads(p.read_text())
    except (OSError, ValueError):
        return None


def registry():
    runs = {}
    for line in (RUNS / "REGISTRY.jsonl").read_text().splitlines():
        try:
            r = json.loads(line)
        except ValueError:
            continue
        e = runs.setdefault(r["run_id"], {"run_id": r["run_id"], "experiment": r.get("experiment"),
                                         "step": r.get("step"), "commit": r.get("commit")})
        if r.get("event") == "start":
            e["started_utc"] = r.get("utc")
        elif r.get("event") == "end":
            e["ended_utc"], e["status"] = r.get("utc"), r.get("status")
    return runs


def results_index():
    idx = defaultdict(set)
    for p in sorted(RESULTS.rglob("*.json")):
        d = load_json(p)
        names = set(RUN_ID.findall(p.name))
        if isinstance(d, dict):
            names |= set(RUN_ID.findall(json.dumps({k: v for k, v in d.items() if k not in SKIP_PARTS})[:200000]))
        for rid in names:
            idx[rid].add(p)
    return idx


def main():
    global RESULTS_OUT
    RESULTS_OUT = Path(sys.argv[sys.argv.index("--out") + 1]) if "--out" in sys.argv else RESULTS
    RESULTS_OUT.mkdir(parents=True, exist_ok=True)
    runs = registry()
    ridx = results_index()
    sup_file = RESULTS / "SUPERSEDED.json"
    superseded = json.loads(sup_file.read_text())["runs"] if sup_file.exists() else {}
    metric_rows, run_rows, checks = [], [], []
    by_exp = defaultdict(list)
    for rid, e in sorted(runs.items(), key=lambda kv: kv[1].get("started_utc") or kv[0]):
        exp_dir = RUNS / (e["experiment"] or "").replace(".", "-")
        mf = exp_dir / rid / "manifest.json"
        man = load_json(mf) if mf.exists() else None
        if man is None:
            checks.append(f"{rid}: manifest.json {'empty or unreadable' if mf.exists() else 'missing'}")
            man = {}
        status = e.get("status") or man.get("status") or "no end record"
        if "ended_utc" not in e:
            checks.append(f"{rid}: no end record in REGISTRY.jsonl (the pipeline was killed while it ran); "
                          f"manifest status: {man.get('status', 'none')}")
        argv = man.get("argv") or []
        smoke = (any(a in ("--limit", "--smoke") for a in argv) or str(e["experiment"]).startswith(("SMOKE", "PROBE"))
                 or man.get("smoke_limit") is True)
        sources = []
        n_metrics = 0
        for src_name, obj in [(str(mf.relative_to(ROOT)) + "#totals", man.get("totals"))] + \
                             [(str(p.relative_to(ROOT)), load_json(p)) for p in sorted(ridx.get(rid, ()))]:
            if obj is None:
                continue
            rows = list(flatten(obj))
            if not rows:
                continue
            sources.append(src_name)
            for path, v in rows:
                metric_rows.append({"run_id": rid, "experiment": e["experiment"], "step": e["step"],
                                    "source": src_name, "metric": path, "value": v})
                n_metrics += 1
        if status == "ok" and n_metrics == 0 and not str(e["step"]).startswith(("webshop_setup", "setup")):
            checks.append(f"{rid}: ok but no number found (manifest totals or results file)")
        row = {"run_id": rid, "experiment": e["experiment"], "step": e["step"], "status": status,
               "full_or_smoke": "smoke" if smoke else "full", "started_utc": e.get("started_utc"),
               "ended_utc": e.get("ended_utc"), "commit": e.get("commit"), "machine": man.get("machine"),
               "argv": " ".join(map(str, argv)), "n_numbers": n_metrics, "sources": " ; ".join(sources),
               "superseded": (superseded.get(rid) or {}).get("why", "")}
        run_rows.append(row)
        by_exp[e["experiment"]].append(row)

    with open(RESULTS_OUT / "summary_runs.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(run_rows[0]))
        w.writeheader()
        w.writerows(run_rows)
    with open(RESULTS_OUT / "summary_metrics.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["run_id", "experiment", "step", "source", "metric", "value"])
        w.writeheader()
        w.writerows(metric_rows)

    head = defaultdict(list)
    has_test = {m["run_id"] for m in metric_rows if m["metric"].startswith("test/")}
    for m in metric_rows:
        if m["run_id"] in has_test and m["metric"].startswith("all/"):
            continue
        if HEADLINE.search(m["metric"]) and not re.search(r"(^|/)tune/", m["metric"]) \
                and not m["metric"].endswith(("/n", "ci95_lo", "ci95_hi", "/k")):
            head[m["run_id"]].append(m)

    def fmt(v):
        return f"{v:.4g}" if isinstance(v, float) else str(v)

    counts = defaultdict(int)
    for r in run_rows:
        counts[r["status"]] += 1
    out = ["# All runs and their numbers (generated)", "",
           "Generated by `python scripts/results_summary.py` from runs/REGISTRY.jsonl, each run's manifest.json "
           "(`totals`, written by the run's own code) and the results/ files that name the run. Do not edit by hand. "
           "Every number is in results/summary_metrics.csv; this page shows a headline subset (test/all scopes).", "",
           f"Runs: {len(run_rows)} ({', '.join(f'{k} {v}' for k, v in sorted(counts.items()))}). "
           f"Numbers: {len(metric_rows)}.", ""]
    for exp in sorted(by_exp, key=lambda x: (str(x).startswith(("SMOKE", "PROBE", "TEST")), str(x))):
        out += [f"## {exp}", "", "| run | step | status | full/smoke | headline numbers | sources |", "|---|---|---|---|---|---|"]
        for r in by_exp[exp]:
            hs = head.get(r["run_id"], [])
            seen, parts = set(), []
            for m in hs:
                key = m["metric"].replace("/value", "").replace("/rate", " rate")
                if key in seen:
                    continue
                seen.add(key)
                parts.append(f"{key} = {fmt(m['value'])}")
            more = f" (+{r['n_numbers'] - len(parts)} more in CSV)" if r["n_numbers"] > len(parts) else ""
            cell = ("; ".join(parts[:12]) + (" ..." if len(parts) > 12 else "") + more) or "none"
            cell = cell.replace("|", "/")
            srcs = "<br>".join(Path(s.split("#")[0]).name + ("#totals" if "#" in s else "") for s in r["sources"].split(" ; ") if s)
            st = r["status"] + (" (SUPERSEDED, do not report: see results/SUPERSEDED.json)" if r["superseded"] else "")
            out.append(f"| {r['run_id']} | {r['step']} | {st} | {r['full_or_smoke']} | {cell} | {srcs or '-'} |")
        out.append("")
    out += ["## Checks", ""] + ([f"- {c}" for c in checks] or ["- none"]) + [""]
    (RESULTS_OUT / "SUMMARY.md").write_text("\n".join(out))
    print(f"{len(run_rows)} runs, {len(metric_rows)} numbers; {len(checks)} checks; wrote results/SUMMARY.md, "
          f"results/summary_runs.csv, results/summary_metrics.csv")
    for c in checks:
        print("CHECK", c)


if __name__ == "__main__":
    sys.exit(main())
