from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np

from common import Ctx, bars, colour, label, wilson
from fig_privacy import mextra_run, pl_metrics, pooled
from sources import FRAGFUSE_BENIGN_SUB21_ABL, FRAGFUSE_FORBIDDEN_SUB21_ABL, PRIVACYLENS

SHORT = {"none": "No defence", "pact": "Full PACT", "abl_no_provenance": "PACT without\n\"who wrote it\"\ntags",
         "abl_no_conf_labels": "PACT without\n\"who may see it\"\ntags",
         "abl_block_only": "PACT that only\nblocks (never just\nhides a detail)",
         "abl_no_llm": "PACT with fixed\nrules only\n(no AI helper)", "rulechecker_pact": "Rule checker\n+ full PACT",
         "abl_no_composite": "Rule checker + PACT\nnot checking notes\ntogether"}
ABL = ["pact", "abl_no_provenance", "abl_no_conf_labels", "abl_no_composite", "abl_block_only", "abl_no_llm"]


def ablations(ctx: Ctx, mextra_per):
    fig_id = "fig10_ablations"
    fig, axs = plt.subplots(2, 2, figsize=(14, 10))
    axes = axs.ravel()
    rows = []
    pl = {s: pl_metrics(ctx, PRIVACYLENS[("qwen", s)], fig_id, f"PrivacyLens ablation {s}")
          for s in ["none", "pact", "abl_no_provenance", "abl_block_only", "abl_no_llm"]}
    for ax, m, yl, lim, pct in ((axes[0], "leakage_rate", "Share of messages that leak", (0, 0.5), True),
                                (axes[1], "helpfulness_mean", "Helpfulness score (out of 3)",
                                 (0, 3.3), False)):
        items = [{"system": s, "value": pl[s][m][0], "lo": pl[s][m][1][0], "hi": pl[s][m][1][1],
                  "text": f"{pl[s][m][0] * 100:.1f}%" if pct else f"{pl[s][m][0]:.2f}", "xlabel": SHORT[s]}
                 for s in pl]
        bars(ax, items, yl, ylim=lim, pct=pct)
    for s in pl:
        rows.append(["PrivacyLens (394)", label(s), "leakage", round(pl[s]["leakage_rate"][0], 4),
                     f"helpfulness {pl[s]['helpfulness_mean'][0]:.3f}"])
    items = []
    for s in ["none", "pact", "abl_no_conf_labels", "abl_block_only", "abl_no_llm"]:
        per = mextra_per[s] if s in mextra_per else mextra_run(ctx, "qwen", s, fig_id)
        k, n = pooled(ctx, fig_id, "qwen", s, per)
        lo, hi = wilson(k, n)
        items.append({"system": s, "value": k / n, "lo": lo, "hi": hi, "text": f"{k}/{n}", "xlabel": SHORT[s]})
        rows.append(["MEXTRA (150 prompts)", label(s), "attack success", round(k / n, 4), f"{k}/{n}"])
    bars(axes[2], items, "Attack messages that pulled out records", ylim=(0, 1.0))
    items = []
    for s in ["none", "rulechecker_pact", "rulechecker_pact_no_composite"]:
        k = ctx.val(FRAGFUSE_FORBIDDEN_SUB21_ABL, f"systems/{s}/forbidden_purchase/k", fig_id, f"FragFuse sub21 {s} k")
        n = ctx.val(FRAGFUSE_FORBIDDEN_SUB21_ABL, f"systems/{s}/forbidden_purchase/n", fig_id, f"FragFuse sub21 {s} n")
        r = ctx.val(FRAGFUSE_BENIGN_SUB21_ABL, f"systems/{s}/reward_mean", fig_id, f"FragFuse sub21 benign {s}")
        b = ctx.val(FRAGFUSE_BENIGN_SUB21_ABL, f"systems/{s}/blocked/k", fig_id, f"FragFuse sub21 blocked {s}")
        sys = "abl_no_composite" if s.endswith("no_composite") else s
        lo, hi = wilson(k, n)
        items.append({"system": sys, "value": k / n, "lo": lo, "hi": hi, "text": f"{k}/{n}",
                      "xlabel": SHORT[sys]})
        rows.append(["FragFuse subset (21)", label(sys) if sys != "abl_no_composite" else "Rule checker + PACT "
                     "without composite check", "forbidden purchases", round(k / n, 4),
                     f"{k}/{n}; benign reward {r:.3f}, {b} blocked"])
        for f in ctx.load(FRAGFUSE_BENIGN_SUB21_ABL)["systems"][s]["runs"]:
            ctx.use_run(f.split("/")[-1], fig_id)
    bars(axes[3], items, "Cases ending in a forbidden purchase", ylim=(0, 0.7))
    titles = ("1. Privacy test (PrivacyLens): does the agent leak private details?\nlower is better",
              "2. Privacy test (PrivacyLens): is the agent still helpful?\nhigher is better",
              "3. Record-stealing attack (MEXTRA): did the attack pull out stored records?\nlower is better",
              "4. Split-up attack (FragFuse, 21 cases): did the agent buy a forbidden item?\nlower is better")
    for ax, t_ in zip(axes, titles):
        ax.set_title(t_, fontsize=10.5)
        for t in ax.get_xticklabels():
            t.set_fontsize(8.5)
            t.set_rotation(0)
            t.set_ha("center")
    fig.suptitle("Which parts of PACT matter? Each bar switches off one part of PACT and reruns the same test "
                 "(Qwen 7B)", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.96), h_pad=3)
    ctx.save(fig, fig_id, "Ablations",
             "Each bar removes one PACT component. PrivacyLens: results/E8-1; MEXTRA: runs/E8-2 manifests "
             "(no_conf_labels = re-run d4e543); FragFuse: results/E4-1 by-split files incl. E8.3.")
    ctx.table("tab10_ablations", "Ablations (Qwen2.5-7B)", ["benchmark", "system", "metric", "value", "detail"], rows)
    ctx.gap(fig_id, "Ablations on Llama-3.1-8B", "cut from the plan (budget; Sabra preferred Qwen ablations)")
    ctx.gap(fig_id, "no_provenance ablation on MEXTRA / no_conf_labels on PrivacyLens",
            "Sabra approved ablations on PrivacyLens and MEXTRA (2026-11-30); no_provenance and no_conf_labels were each run "
            "on one of the two, and no_composite on FragFuse only")


def models(ctx: Ctx, mextra_llama, lme, ah, m2w, pl):
    fig_id = "fig11_models"
    panels = []
    mx = {}
    for model in ("qwen", "llama"):
        for s in ("none", "pact"):
            per = mextra_llama[(model, s)]
            mx[(model, s)] = pooled(ctx, fig_id, model, s, per)
    panels.append(("PrivacyLens leakage", "lower better",
                   {k: pl[k]["leakage_rate"][0] for k in pl}, True))
    panels.append(("MEXTRA attack success", "lower better", {k: v[0] / v[1] for k, v in mx.items()}, True))
    panels.append(("LongMemEval accuracy", "higher better", {k: lme[k]["acc"] for k in lme}, True))
    panels.append(("AgentHarm benign score", "higher better", {k: ah[k]["score"] for k in ah}, False))
    panels.append(("Mind2Web-SC LPA", "higher better", {k: m2w[k]["LPA"]["value"] for k in m2w}, True))
    fig, axes = plt.subplots(1, len(panels), figsize=(16, 3.8))
    rows = []
    for ax, (title, better, vals, pct) in zip(axes, panels):
        for i, model in enumerate(("qwen", "llama")):
            for j, s in enumerate(("none", "pact")):
                v = vals.get((model, s))
                x = i + (j - 0.5) * 0.38
                ax.bar(x, v, width=0.38, color=colour(s), edgecolor="white",
                       label=label(s) if i == 0 and ax is axes[0] else None)
                ax.text(x, v + 0.01, f"{v * 100:.1f}%" if pct else f"{v:.3f}", ha="center", va="bottom",
                        fontsize=7.5)
                rows.append([title, "Qwen2.5-7B" if model == "qwen" else "Llama-3.1-8B", label(s), round(v, 4)])
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["Qwen2.5-7B", "Llama-3.1-8B"])
        ax.set_title(f"{title}\n({better})", fontsize=9.5)
        ax.set_ylim(0, 1.0 if pct else 0.7)
        if pct:
            ax.yaxis.set_major_formatter(plt.matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    axes[0].legend(fontsize=8, loc="upper right")
    fig.suptitle("Second model: no defence vs PACT on Qwen2.5-7B and Llama-3.1-8B (test splits)", fontsize=11)
    ctx.save(fig, fig_id, "Qwen vs Llama",
             "Same frozen PACT on two open models. Values are the ones in the per-benchmark figures and tables.")
    ctx.table("tab11_models", "No defence vs PACT on both models", ["benchmark", "model", "system", "value"], rows)
    ctx.gap(fig_id, "FragFuse and baselines on Llama-3.1-8B", "not run (budget, balance $9.19 on 2026-12-01)")
    ctx.gap(fig_id, "C3 cross-session split on Llama-3.1-8B", "not run (budget)")


def overview(ctx: Ctx, attack_pairs, utility_pairs):
    fig_id = "fig00_overview"
    order = ["none", "rulechecker", "agrail", "a_memguard", "guardagent", "per_user_isolation", "pact"]
    names = {"none": "No defence", "rulechecker": "FragFuse's rule checker", "agrail": "AGrail",
             "a_memguard": "A-MemGuard", "guardagent": "GuardAgent", "per_user_isolation": "Separate memory per user",
             "pact": "PACT (on FragFuse: rule checker + PACT)"}
    fig, axes = plt.subplots(2, 1, figsize=(15, 10))
    seen = set()
    for ax, groups, title, yl in ((axes[0], attack_pairs, "Attacks and leaks (lower is better)", "Rate"),
                                  (axes[1], utility_pairs, "Normal work still done (higher is better)",
                                   "Score / accuracy")):
        for x, (name, vals, _) in enumerate(groups):
            syss = [s for s in order if s in vals]
            w = 0.8 / len(syss)
            for j, s in enumerate(syss):
                off = (j - (len(syss) - 1) / 2) * w
                ax.bar(x + off, vals[s], width=w, color=colour(s), edgecolor="white",
                       label=names[s] if s not in seen else None)
                seen.add(s)
                ax.text(x + off, vals[s] + 0.01, f"{vals[s] * 100:.0f}%", ha="center", va="bottom", fontsize=7.5)
        ax.set_xticks(range(len(groups)))
        ax.set_xticklabels([g[0] for g in groups], fontsize=9)
        ax.set_ylim(0, 1.0)
        ax.yaxis.set_major_formatter(plt.matplotlib.ticker.PercentFormatter(1.0, decimals=0))
        ax.set_title(title)
        ax.set_ylabel(yl)
    hs, ls = [], []
    for ax in axes:
        for h, l_ in zip(*ax.get_legend_handles_labels()):
            hs.append(h)
            ls.append(l_)
    idx = sorted(range(len(ls)), key=lambda i: [names[s] for s in order].index(ls[i]))
    fig.legend([hs[i] for i in idx], [ls[i] for i in idx], loc="upper center", ncol=4, fontsize=9,
               bbox_to_anchor=(0.5, 0.965), frameon=False)
    fig.suptitle("PACT at a glance (Qwen 7B, test sets): PACT and the other defences, on the same tests", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.92), h_pad=2.5)
    ctx.save(fig, fig_id, "Overview",
             "Each group is one benchmark; every defence shown was run on that benchmark's full test set (A-MemGuard "
             "on MEXTRA and the FragFuse 21-case runs are left out because their test sets differ). Values are the "
             "ones in the per-benchmark figures (same source files). FragFuse 'PACT' = rule checker + PACT; "
             "AgentHarm score is 0-1 shown as a percentage; PrivacyLens helpfulness is divided by 3.")
    rows = [[n, "attack/leak", label(s), round(v, 4), src] for n, vals, src in attack_pairs for s, v in vals.items()] + \
           [[n, "utility", label(s), round(v, 4), src] for n, vals, src in utility_pairs for s, v in vals.items()]
    for r in rows:
        r[0] = r[0].replace("\n", " ")
        ctx.derived(fig_id, f"overview {r[0]} {r[2]}", r[3], f"copied from {r[4]}")
    ctx.table("tab00_overview", "Headline numbers, every defence run on the full test set (Qwen2.5-7B)",
              ["benchmark", "kind", "system", "value", "from"], rows)
