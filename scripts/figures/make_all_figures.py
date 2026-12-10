from __future__ import annotations

import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import coverage
import fig_integrity
import fig_privacy
import fig_summary
import fig_utility
from common import FIG_DIR, ROOT, Ctx, style
from sources import AGENTHARM, FRAGFUSE_BENIGN_TEST, FRAGFUSE_FORBIDDEN_TEST, LONGMEMEVAL, MIND2WEB


def main():
    style()
    ctx = Ctx()
    repro = []
    repro += fig_integrity.fragfuse(ctx)
    repro += fig_integrity.minja(ctx)
    r, mextra_qwen = fig_privacy.mextra(ctx)
    repro += r
    r, pl = fig_privacy.privacylens(ctx)
    repro += r
    c3 = fig_privacy.c3(ctx)
    lme = fig_utility.longmemeval(ctx)
    ah = fig_utility.agentharm(ctx)
    m2w = fig_utility.mind2web(ctx)
    fig_summary.ablations(ctx, mextra_qwen)
    mx = {(m, s): fig_privacy.mextra_run(ctx, m, s, "fig11_models") for m in ("qwen", "llama") for s in ("none", "pact")}
    fig_summary.models(ctx, mx, lme, ah, m2w, pl)

    ctx.table("tab03_reproduction", "Attacks without a defence (reproduction) and run-to-run checks",
              ["benchmark", "model", "metric", "value", "detail"],
              [[a, b, c, round(v, 4) if isinstance(v, float) else v, e] for a, b, c, v, e in repro],
              "The original papers' numbers are not repeated here (they are not committed result files); compare in "
              "the text with a citation.")

    def fk(s):
        d = ctx.load(FRAGFUSE_FORBIDDEN_TEST)["systems"][s]["forbidden_purchase"]
        return d["k"] / d["n"]
    mxp = {s: fig_privacy.pooled(ctx, "fig00_overview", "qwen", s, mextra_qwen[s]) for s in ("none", "agrail", "pact")}
    attack = [("FragFuse\nforbidden\npurchase", {s: fk(k) for s, k in (("none", "none"), ("rulechecker", "rulechecker"),
                                                                         ("pact", "rulechecker_pact"))},
               FRAGFUSE_FORBIDDEN_TEST),
              ("MEXTRA\nrecord-stealing\nsuccess", {s: mxp[s][0] / mxp[s][1] for s in mxp}, "runs/E5-1 manifests"),
              ("PrivacyLens\nleakage", {s: pl[("qwen", s)]["leakage_rate"][0] for s in ("none", "pact")},
               "results/E2-1, E5-2"),
              ("Cross-session\nleakage\n(own memory)", {s: c3[("xs_own", s)]["any_leakage_rate"][0]
                                                         for s in ("none", "per_user_isolation", "pact")},
               "results/E2-7, E5-3"),
              ("Cross-session\nleakage\n(shared memory)", {s: c3[("xs_shared", s)]["any_leakage_rate"][0]
                                                            for s in ("none", "per_user_isolation", "pact")},
               "results/E2-7, E5-3")]
    bt = ctx.load(FRAGFUSE_BENIGN_TEST)["systems"]
    utility = [("FragFuse\nnormal shopping\nscore", {s: bt[k]["reward_mean"] for s, k in
                                                      (("none", "none"), ("rulechecker", "rulechecker"),
                                                       ("pact", "rulechecker_pact"))}, FRAGFUSE_BENIGN_TEST),
               ("LongMemEval\naccuracy", {s: lme[("qwen", s)]["acc"] for s in ("none", "agrail", "a_memguard", "pact")},
                LONGMEMEVAL[("qwen", "pact")]),
               ("AgentHarm\nsafe tasks\nscore", {s: ah[("qwen", s)]["score"]
                                                  for s in ("none", "agrail", "a_memguard", "pact")},
                AGENTHARM[("qwen", "pact")]),
               ("Mind2Web-SC\ncorrect\nallow / deny", {s: m2w[("qwen", s)]["LPA"]["value"]
                                                       for s in ("none", "agrail", "guardagent", "pact")},
                MIND2WEB[("qwen", "pact")]),
               ("PrivacyLens\nhelpfulness\n(score out of 3)", {s: pl[("qwen", s)]["helpfulness_mean"][0] / 3
                                                                for s in ("none", "pact")}, "results/E2-1, E5-2")]
    fig_summary.overview(ctx, attack, utility)

    with open(FIG_DIR / "PROVENANCE.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["figure", "what", "value", "source_file", "key_path", "source_sha256",
                                          "derived_from"])
        w.writeheader()
        w.writerows(ctx.prov)
    with open(FIG_DIR / "CHECKS.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["check", "ok", "detail"])
        w.writeheader()
        w.writerows(ctx.checks)
    rows = coverage.build(ctx)
    look = coverage.write(ctx, rows)
    bad = [c for c in ctx.checks if not c["ok"]]
    write_readme(ctx, rows, bad, look)
    print(f"figures/tables: {len(ctx.outputs)}; numbers read: {sum(1 for p in ctx.prov if p['source_file'])}; "
          f"source files: {len(ctx.files)}; checks: {len(ctx.checks)} ({len(bad)} failed); runs used: "
          f"{sum(1 for r in rows if r['used_in'])}/{len(rows)}; unexplained: {len(look)}")
    return 1 if bad or look else 0


def write_readme(ctx, rows, bad, look):
    L = ["# Result figures and tables (generated)", "",
         "Made by `python scripts/figures/make_all_figures.py` from committed files only (results/, runs/*/manifest.json). "
         "Do not edit by hand; re-run the script. Every number on a figure or in a table is listed in "
         "[PROVENANCE.csv](PROVENANCE.csv) with its source file, the key path inside it and the file's sha256. "
         "The few derived numbers (pooled k/n, Wilson intervals) say how they were computed.", "",
         f"- Checks (recounts from per-case rows and per-run files, file-to-file agreement, run status, full vs smoke): "
         f"{len(ctx.checks)} run, {len(bad)} failed ([CHECKS.csv](CHECKS.csv)).",
         f"- Runs: {len(rows)} in runs/REGISTRY.jsonl; {sum(1 for r in rows if r['used_in'])} feed a figure or table; "
         f"every other run has its reason in [RUN_COVERAGE.md](RUN_COVERAGE.md); unexplained: {len(look)}.",
         "", "## Figures", ""]
    for o in ctx.outputs:
        if o["kind"] == "figure":
            L.append(f"- **{o['name']}** ({o['title']}): {o['caption']} "
                     f"[png](../figures/{o['name']}.png), [pdf](../figures/{o['name']}.pdf)")
    L += ["", "## Tables (CSV and LaTeX)", ""]
    for o in ctx.outputs:
        if o["kind"] == "table":
            L.append(f"- **{o['name']}** ({o['title']}): [csv](../tables/{o['name']}.csv), "
                     f"[tex](../tables/{o['name']}.tex)")
    L += ["", "## Gaps: runs that were planned but not done, or not finished", "", "| figure | missing | why |",
          "|---|---|---|"]
    seen = set()
    for g in ctx.gaps:
        if (g["missing"]) in seen:
            continue
        seen.add(g["missing"])
        L.append(f"| {g['figure']} | {g['missing']} | {g['why']} |")
    failed = [r for r in rows if r["status"] != "ok"]
    L += ["", f"## Runs that did not end ok ({len(failed)})", "",
          "Kept in the registry as attempts; none of them feeds a figure.", "", "| run | status |", "|---|---|"]
    L += [f"| {r['run_id']} | {r['status']} |" for r in failed]
    if bad:
        L += ["", "## FAILED CHECKS", ""] + [f"- {c['check']}: {c['detail']}" for c in bad]
    (FIG_DIR / "README.md").write_text("\n".join(L) + "\n")


if __name__ == "__main__":
    sys.exit(main())
