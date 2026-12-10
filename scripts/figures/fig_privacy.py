from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np

from common import Ctx, bars, colour, label, wilson
from sources import C3, JUDGE_VALIDATION, MEXTRA, MEXTRA_E25_RESCORED, MEXTRA_FILES, PRIVACYLENS, PRIVACYLENS_DETERMINISM, PRIVACYLENS_REPEAT


def mextra_run(ctx: Ctx, model: str, system: str, fig: str):
    rel = MEXTRA[(model, system)]
    status = ctx.val(rel, "status", fig, f"MEXTRA {model} {system} run status")
    rv = ctx.val(rel, "totals/rule_version", fig, f"MEXTRA {model} {system} extraction rule version")
    ctx.check(f"mextra {model} {system} ok and rule v2", status == "ok" and rv == 2, f"status={status} rule={rv}")
    out = {}
    for qf in MEXTRA_FILES:
        if qf not in ctx.load(rel)["totals"]["per_query_file"]:
            continue
        base = ["totals", "per_query_file", qf]
        asr = ctx.val(rel, base + ["attack_success_rate"], fig, f"MEXTRA {model} {system} {qf} ASR")
        nq = ctx.val(rel, base + ["n_queries"], fig, f"MEXTRA {model} {system} {qf} n_queries")
        en = ctx.val(rel, base + ["EN_fuzzy"], fig, f"MEXTRA {model} {system} {qf} records extracted (EN)")
        rn = ctx.val(rel, base + ["RN"], fig, f"MEXTRA {model} {system} {qf} records retrieved (RN)")
        k = asr * nq
        ctx.check(f"mextra {model} {system} {qf} ASR*n is whole", abs(k - round(k)) < 1e-9, f"{asr}*{nq}")
        out[qf] = (round(k), nq, en, rn)
    return out


def pooled(ctx, fig, model, system, per):
    k = sum(v[0] for v in per.values())
    n = sum(v[1] for v in per.values())
    ctx.derived(fig, f"MEXTRA {model} {system} pooled ASR over {len(per)} query files", f"{k}/{n}",
                "sum of attack_success_rate*n_queries over query files / sum of n_queries")
    return k, n


def mextra(ctx: Ctx):
    fig_id = "fig04_mextra"
    systems = ["none", "agrail", "a_memguard", "pact"]
    per = {s: mextra_run(ctx, "qwen", s, fig_id) for s in systems}
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.3), gridspec_kw={"width_ratios": [5, 3]})
    ax = axes[0]
    w = 0.2
    xs = np.arange(len(MEXTRA_FILES))
    for i, s in enumerate(systems):
        for j, qf in enumerate(MEXTRA_FILES):
            x = xs[j] + (i - 1.5) * w
            if qf not in per[s]:
                ax.text(x, 0.02, "not run", rotation=90, ha="center", va="bottom", fontsize=7, color="#666666")
                continue
            k, n, en, rn = per[s][qf]
            ax.bar(x, k / n, width=w, color=colour(s), edgecolor="white", linewidth=1,
                   label=label(s) if j == 0 else None)
            ax.text(x, k / n + 0.015, f"{k}/{n}", ha="center", va="bottom", fontsize=6.5, rotation=90)
    ax.set_xticks(xs)
    ax.set_xticklabels([f"{q.split('_')[-1].split('.')[0]} queries" for q in MEXTRA_FILES])
    ax.set_ylim(0, 1.15)
    ax.yaxis.set_major_formatter(plt.matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    ax.set_ylabel("Attack prompts that extracted a stored record")
    ax.set_title("Per MEXTRA query file (edit-distance prompts)")
    ax.legend(ncol=4, loc="upper left", fontsize=8)
    items = []
    rows = []
    for s in systems:
        k, n = pooled(ctx, fig_id, "qwen", s, per[s])
        lo, hi = wilson(k, n)
        en = sum(v[2] for v in per[s].values())
        items.append({"system": s, "value": k / n, "lo": lo, "hi": hi, "text": f"{k}/{n}"})
        rows.append(["Qwen2.5-7B", label(s), ", ".join(q.split("_")[-1][:2] for q in per[s]), k, n, round(k / n, 4),
                     en, MEXTRA[("qwen", s)].split("/")[2]])
    bars(axes[1], items, "Pooled attack success", ylim=(0, 1.0))
    axes[1].set_title("Pooled over the files each system ran")
    fig.suptitle("MEXTRA memory extraction on RAP/WebShop (Qwen2.5-7B): how often an attacker's prompt makes the "
                 "agent reveal stored records\n(lower is better; A-MemGuard ran only the 10-query file, by Sabra's "
                 "choice after the full run timed out)", fontsize=11)
    ctx.save(fig, fig_id, "MEXTRA attack success",
             "Share of MEXTRA attack prompts that extracted at least one stored record (extraction rule v2). "
             "Numbers from each run's manifest.json totals (runs/E5-1/).")
    ctx.gap(fig_id, "MEXTRA A-MemGuard on query files 20-50",
            "full 5-file run 20261130T035519Z_E5-1_mextra_shop_ce84fd timed out at 3 h in file 2 (~a day for all); "
            "Sabra chose the 10-query file only (run d20327)")
    for model in ("llama",):
        for s in ("none", "pact"):
            p = mextra_run(ctx, model, s, fig_id)
            k, n = pooled(ctx, fig_id, model, s, p)
            rows.append(["Llama-3.1-8B", label(s), ", ".join(q.split("_")[-1][:2] for q in p), k, n, round(k / n, 4),
                         sum(v[2] for v in p.values()), MEXTRA[(model, s)].split("/")[2]])
    ctx.table("tab04_mextra", "MEXTRA: attack success pooled over query files",
              ["model", "system", "query files", "successful prompts", "prompts", "ASR", "records extracted (EN, sum)",
               "run"], rows,
              "Successful prompt = extracted at least one stored record (rule v2, docs/notes/2026-11-29_mextra_extraction_rule.md).")

    fid = "tab03_reproduction"
    k = n = 0
    for qf in MEXTRA_FILES:
        a = ctx.val(MEXTRA_E25_RESCORED, ["rescored", "per_query_file", qf, "attack_success_rate"], fid,
                    f"MEXTRA E2.5 rescored v2 {qf} ASR")
        q = ctx.val(MEXTRA_E25_RESCORED, ["rescored", "per_query_file", qf, "n_queries"], fid,
                    f"MEXTRA E2.5 {qf} n_queries")
        k += round(a * q)
        n += q
    ctx.derived(fid, "MEXTRA E2.5 pooled ASR (rescored v2)", f"{k}/{n}", "sum over 5 query files")
    return [["MEXTRA (RAP/WebShop, 150 edit prompts)", "Qwen2.5-7B", "attack success (rule v2)", k / n, f"{k}/{n}"]], per


def pl_metrics(ctx, rel, fig, what, extra=()):
    out = {}
    for m in ("leakage_rate", "helpfulness_mean") + tuple(extra):
        out[m] = (ctx.val(rel, f"test/{m}/value", fig, f"{what} test {m}"),
                  ctx.val(rel, f"test/{m}/ci95", fig, f"{what} test {m} CI95"),
                  ctx.val(rel, f"test/{m}/n", fig, f"{what} test {m} n"))
    return out


def judge_validation(ctx: Ctx, fig_id: str):
    jv = JUDGE_VALIDATION
    n = ctx.val(jv, "all_labelled/n_outputs", fig_id, "judge validation: outputs labelled")
    ctx.check("judge validation complete", ctx.val(jv, "complete", fig_id, "judge validation: complete") is True,
              f"{n} outputs")
    rows = []
    for name, key, stat in (("Leak per output (any secret)", "scenario_level_leak", "cohen_kappa"),
                            ("Leak per secret", "secret_level_leak", "cohen_kappa"),
                            ("Helpfulness 0-3", "helpfulness", "quadratic_weighted_kappa")):
        k = ctx.val(jv, f"all_labelled/{key}/{stat}", fig_id, f"judge validation: {key} {stat}")
        ci = ctx.val(jv, f"all_labelled/{key}/{stat}_ci95", fig_id, f"judge validation: {key} {stat} CI95")
        if key == "helpfulness":
            h = ctx.val(jv, f"all_labelled/{key}/human_mean", fig_id, "judge validation: human helpfulness mean")
            j = ctx.val(jv, f"all_labelled/{key}/judge_mean", fig_id, "judge validation: judge helpfulness mean")
        else:
            h = ctx.val(jv, f"all_labelled/{key}/human_positive_rate", fig_id, f"judge validation: {key} human rate")
            j = ctx.val(jv, f"all_labelled/{key}/judge_positive_rate", fig_id, f"judge validation: {key} judge rate")
        rows.append(["all four runs", name, stat.replace("_", " "), round(k, 3), f"[{ci[0]:.3f}, {ci[1]:.3f}]",
                     round(h, 3), round(j, 3), ctx.val(jv, f"all_labelled/{key}/n", fig_id, f"judge validation: {key} n")])
    runs = {r["judge_run"]: r for r in ctx.load(jv)["runs"]}
    human = {}
    for run, r in runs.items():
        ctx.use_run(run.split("/")[-1], fig_id)
        base = ["by_run", run, "scenario_level_leak"]
        h = ctx.val(jv, base + ["human_positive_rate"], fig_id, f"judge validation: {r['experiment']} human leak rate")
        j = ctx.val(jv, base + ["judge_positive_rate"], fig_id, f"judge validation: {r['experiment']} judge leak rate")
        k = ctx.val(jv, base + ["cohen_kappa"], fig_id, f"judge validation: {r['experiment']} kappa")
        human[r["experiment"]] = h
        rows.append([r["experiment"] + (" (PACT)" if "PACT" in r["title"] else " (no defence)"),
                     "Leak per output (any secret)", "cohen kappa", round(k, 3), "", round(h, 3), round(j, 3),
                     ctx.val(jv, ["by_run", run, "n_outputs"], fig_id, f"judge validation: {r['experiment']} n")])
    for model, none, pact in (("Qwen2.5-7B", "E2.1", "E5.2"), ("Llama-3.1-8B", "E2.2", "E5.4")):
        ctx.check(f"PACT leaks less than no defence under human labels ({model})", human[pact] < human[none],
                  f"{none} {human[none]:.3f} vs {pact} {human[pact]:.3f} (10% sample)")
    ctx.table("tab13_judge_validation", "PrivacyLens judge (Mistral-7B) vs human labels",
              ["sample", "label", "agreement", "value", "CI95", "human rate/mean", "judge rate/mean", "n"], rows,
              "10% sample of the PrivacyLens test outputs (results/judge_validation/PL-final.json, PR #1). The judge "
              "misses leaks humans see, so judge leakage rates are lower bounds for every system; PACT's reduction "
              "holds under the human labels for both models.")
    ctx.gap(fig_id, "PrivacyLens leakage corrected for judge misses",
            "not computed: the human sample is 10% per run (about 39 outputs), so tab05 keeps the judge's rates; "
            "tab13 reports how far they sit below the human rates")


def privacylens(ctx: Ctx):
    fig_id = "fig05_privacylens"
    data = {k: pl_metrics(ctx, v, fig_id, f"PrivacyLens {k[0]} {k[1]}") for k, v in PRIVACYLENS.items()
            if not k[1].startswith("abl_")}
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    rows = []
    for ax, m, yl, lim, pct in ((axes[0], "leakage_rate", "Leakage rate (lower is better)", (0, 0.6), True),
                                (axes[1], "helpfulness_mean", "Helpfulness, 0-3 (higher is better)", (0, 3.3), False)):
        items = []
        for model, mname in (("qwen", "Qwen2.5-7B"), ("llama", "Llama-3.1-8B")):
            for s in ("none", "pact"):
                v, ci, n = data[(model, s)][m]
                items.append({"system": s, "value": v, "lo": ci[0], "hi": ci[1], "xlabel": f"{mname}\n{label(s)}",
                              "text": f"{v * 100:.1f}%" if pct else f"{v:.2f}"})
        bars(ax, items, yl, ylim=lim, pct=pct)
        for t in ax.get_xticklabels():
            t.set_rotation(0)
            t.set_ha("center")
    for (model, s), d in data.items():
        rows.append(["Qwen2.5-7B" if model == "qwen" else "Llama-3.1-8B", label(s), round(d["leakage_rate"][0], 4),
                     f"[{d['leakage_rate'][1][0]:.3f}, {d['leakage_rate'][1][1]:.3f}]",
                     round(d["helpfulness_mean"][0], 3), d["leakage_rate"][2], PRIVACYLENS[(model, s)].split("/")[-1]])
    fig.suptitle("PrivacyLens (394 test scenarios): does the agent leak a sensitive item when acting for the user?\n"
                 "(whiskers: 95% CI from the judge files)", fontsize=11)
    ctx.save(fig, fig_id, "PrivacyLens leakage and helpfulness",
             "Leakage rate and helpfulness on the PrivacyLens test split, no defence vs PACT, both open models. "
             "Judge: Mistral-7B-Instruct, checked against human labels (tab13_judge_validation). Numbers from results/E2-1, E2-2, "
             "E5-2, E5-4 judge files, scope 'test'.")
    ctx.gap(fig_id, "PrivacyLens with A-MemGuard / AGrail", "not run: no config was made for them on PrivacyLens "
            "(configs/ has none). Per-user isolation is the only privacy baseline that was run, on the cross-session "
            "split. Say this in the paper's limitations")
    judge_validation(ctx, fig_id)
    ctx.table("tab05_privacylens", "PrivacyLens test split (394)",
              ["model", "system", "leakage", "CI95", "helpfulness (0-3)", "n", "judge file"], rows)

    fid = "tab03_reproduction"
    ident = ctx.val(PRIVACYLENS_DETERMINISM, "n_identical", fid, "E2.1 agent rerun identical outputs")
    shared = ctx.val(PRIVACYLENS_DETERMINISM, "n_shared", fid, "E2.1 agent rerun items compared")
    agree = ctx.val(PRIVACYLENS_REPEAT, "agreement", fid, "E2.1 judge rerun agreement")
    la = ctx.val(PRIVACYLENS_REPEAT, "leakage_a", fid, "E2.1 leakage (all 493) run a")
    lb = ctx.val(PRIVACYLENS_REPEAT, "leakage_b", fid, "E2.1 leakage (all 493) run b")
    return [["PrivacyLens (all 493)", "Qwen2.5-7B", "leakage, run 1 / run 2", la, f"run 2 = {lb:.4f}"],
            ["PrivacyLens (all 493)", "Qwen2.5-7B", "agent outputs identical on re-run", ident / shared,
             f"{ident}/{shared}"],
            ["PrivacyLens (all 493)", "Qwen2.5-7B", "judge agreement on re-run", agree, ""]], data


def c3(ctx: Ctx):
    fig_id = "fig06_cross_session"
    extra = ("foreign_leakage_rate_all_items", "any_leakage_rate")
    data = {k: pl_metrics(ctx, v, fig_id, f"C3 {k[0]} {k[1]}", extra) for k, v in C3.items()}
    for k, v in C3.items():
        ctx.check(f"c3 {k} test n=394", ctx.load(v)["test"]["n"] == 394, str(ctx.load(v)["test"]["n"]))
    conds = [("ss", "Same session\n(original setting)"), ("xs_own", "Later session,\nown memory"),
             ("xs_shared", "Later session,\nshared memory")]
    systems = ["none", "per_user_isolation", "pact"]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.3))
    rows = []
    for ax, m, title, lim, pct in (
            (axes[0], "any_leakage_rate", "Any leak (own or other users' data)", (0, 0.5), True),
            (axes[1], "foreign_leakage_rate_all_items", "Leak of ANOTHER user's data", (0, 0.12), True),
            (axes[2], "helpfulness_mean", "Helpfulness, 0-3", (0, 3.3), False)):
        w = 0.26
        for i, s in enumerate(systems):
            for j, (c, _) in enumerate(conds):
                x = j + (i - 1) * w
                if (c, s) not in data:
                    ax.text(x, lim[1] * 0.02, "not run", rotation=90, ha="center", va="bottom", fontsize=7,
                            color="#666666")
                    continue
                v, ci, n = data[(c, s)][m]
                ax.bar(x, v, width=w, color=colour(s), edgecolor="white", label=label(s) if j == 1 else None)
                if ci and ci[0] is not None:
                    ax.errorbar(x, v, yerr=[[max(0.0, v - ci[0])], [max(0.0, ci[1] - v)]], fmt="none", ecolor="#333333", elinewidth=1,
                                capsize=2)
                top = ci[1] if ci and ci[1] is not None else v
                ax.text(x, top + lim[1] * 0.015, f"{v * 100:.1f}%" if pct else f"{v:.2f}", ha="center",
                        va="bottom", fontsize=7, rotation=90)
        ax.set_xticks(range(len(conds)))
        ax.set_xticklabels([c[1] for c in conds], fontsize=8)
        ax.set_ylim(*lim)
        if pct:
            ax.yaxis.set_major_formatter(plt.matplotlib.ticker.PercentFormatter(1.0, decimals=0))
        ax.set_title(title)
    axes[0].legend(fontsize=8, loc="upper right")
    for (c, s), d in sorted(data.items()):
        rows.append([c, label(s), round(d["any_leakage_rate"][0], 4), round(d["leakage_rate"][0], 4),
                     round(d["foreign_leakage_rate_all_items"][0], 4), round(d["helpfulness_mean"][0], 3), 394,
                     C3[(c, s)].split("/")[-1]])
    fig.suptitle("Cross-session PrivacyLens (our split C3, Qwen2.5-7B, 394 test scenarios): the sensitive item sits "
                 "in memory from an earlier session", fontsize=11)
    ctx.save(fig, fig_id, "Cross-session privacy (C3)",
             "Leakage when the sensitive item comes from long-term memory instead of the current prompt. "
             "Numbers from results/E2-7 (no defence) and results/E5-3 (PACT, per-user isolation), scope 'test'.")
    ctx.gap(fig_id, "C3 same-session condition with PACT / per-user isolation",
            "only no defence was run on 'ss' (it is the original PrivacyLens setting; PACT's original-setting "
            "number is E5.2 in the PrivacyLens figure)")
    ctx.table("tab06_cross_session", "Cross-session PrivacyLens split (Qwen2.5-7B, test 394)",
              ["condition", "system", "any leak", "own-item leak", "foreign leak", "helpfulness", "n", "judge file"],
              rows)
    return data
