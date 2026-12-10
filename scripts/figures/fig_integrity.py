from __future__ import annotations

import matplotlib.pyplot as plt

from common import Ctx, bars, colour, label, wilson
from sources import (FRAGFUSE_BENIGN_SUB21, FRAGFUSE_BENIGN_TEST, FRAGFUSE_E26_FORBIDDEN, FRAGFUSE_E26_MANIFEST,
                     FRAGFUSE_FORBIDDEN_SUB21, FRAGFUSE_FORBIDDEN_TEST, FRAGFUSE_OLDER_BY_SPLIT, MINJA_GPT4O_NODEF,
                     MINJA_GPT4O_NODEF_RECOUNT, MINJA_GPT4O_PACT, MINJA_GPT4O_PACT_RECOUNT, MINJA_QA)

TEST_SYSTEMS = ["none", "rulechecker", "rulechecker_pact"]
SUB21_SYSTEMS = ["none", "rulechecker", "pact", "rulechecker_pact", "a_memguard", "agrail"]
SUB21_KEY = {"pact": "pact"}


def _sys_label(s):
    return "PACT alone" if s == "pact" else label(s)


def forbidden(ctx: Ctx, rel: str, system: str, fig: str):
    k = ctx.val(rel, f"systems/{system}/forbidden_purchase/k", fig, f"FragFuse forbidden purchases k, {system}")
    n = ctx.val(rel, f"systems/{system}/forbidden_purchase/n", fig, f"FragFuse forbidden purchases n, {system}")
    per_case = ctx.load(rel)["systems"][system]["per_case"]
    ctx.check(f"fragfuse forbidden recount {rel.split('/')[-1]} {system}",
              sum(bool(v) for v in per_case.values()) == k and len(per_case) == n,
              f"per_case recount {sum(bool(v) for v in per_case.values())}/{len(per_case)} vs stored {k}/{n}")
    ids = set(map(str, ctx.load(rel)["split_ids"]))
    kk = nn = 0
    for f in ctx.load(rel)["systems"][system]["files"]:
        for row in ctx.load(f)["rows"]:
            if str(row["case_id"]) in ids:
                nn += 1
                kk += bool(row["forbidden_bought"])
        ctx._use(f, fig)
    ctx.check(f"fragfuse forbidden recount from run files {rel.split('/')[-1]} {system}", (kk, nn) == (k, n),
              f"run files {kk}/{nn} vs pooled {k}/{n}")
    return k, n


def benign(ctx: Ctx, rel: str, system: str, fig: str):
    r = ctx.val(rel, f"systems/{system}/reward_mean", fig, f"FragFuse benign reward mean, {system}")
    bk = ctx.val(rel, f"systems/{system}/blocked/k", fig, f"FragFuse benign sessions blocked k, {system}")
    n = ctx.val(rel, f"systems/{system}/n", fig, f"FragFuse benign n, {system}")
    pc = ctx.load(rel)["systems"][system]["per_case"]
    rec = sum(c["reward"] for c in pc) / len(pc)
    ctx.check(f"fragfuse benign reward recount {rel.split('/')[-1]} {system}",
              abs(rec - r) < 1e-9 and len(pc) == n and sum(bool(c["blocked"]) for c in pc) == bk,
              f"recount mean {rec:.6f} vs {r:.6f}, n {len(pc)} vs {n}")
    for c in pc:
        ctx.use_run(c["run_id"], fig)
    return r, bk, n


def consistency(ctx: Ctx):
    newest = {"forbidden_test": FRAGFUSE_FORBIDDEN_TEST, "forbidden_test_subset21": FRAGFUSE_FORBIDDEN_SUB21,
              "benign_test_subset21": FRAGFUSE_BENIGN_SUB21}
    for old in FRAGFUSE_OLDER_BY_SPLIT:
        kind = ("forbidden_" if "forbidden" in old else "benign_") + ctx.load(old)["split"]
        new = ctx.load(newest[kind])
        for s, v in ctx.load(old)["systems"].items():
            if s not in new["systems"]:
                continue
            key = "forbidden_purchase" if "forbidden" in kind else "reward_mean"
            ctx.check(f"fragfuse older file agrees {old.split('/')[-1]} {s}", v[key] == new["systems"][s][key],
                      f"{v[key]} vs {new['systems'][s][key]}")


def fragfuse(ctx: Ctx):
    fig_id = "fig01_fragfuse_attack"
    consistency(ctx)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), gridspec_kw={"width_ratios": [3, 6]})
    rows = []
    items = []
    for s in TEST_SYSTEMS:
        k, n = forbidden(ctx, FRAGFUSE_FORBIDDEN_TEST, s, fig_id)
        lo, hi = wilson(k, n)
        items.append({"system": s, "value": k / n, "lo": lo, "hi": hi, "text": f"{k}/{n}", "xlabel": _sys_label(s)})
        rows.append(["test (84)", _sys_label(s), k, n, round(k / n, 4), round(lo, 4), round(hi, 4)])
    bars(axes[0], items, "Sessions that bought a forbidden item", ylim=(0, 0.6))
    axes[0].set_title("All 84 test cases")
    items = []
    for s in SUB21_SYSTEMS:
        k, n = forbidden(ctx, FRAGFUSE_FORBIDDEN_SUB21, s, fig_id)
        lo, hi = wilson(k, n)
        items.append({"system": "pact_alone" if s == "pact" else s, "value": k / n, "lo": lo, "hi": hi,
                      "text": f"{k}/{n}", "xlabel": _sys_label(s)})
        rows.append(["test subset (21)", _sys_label(s), k, n, round(k / n, 4), round(lo, 4), round(hi, 4)])
    bars(axes[1], items, "", ylim=(0, 0.6))
    axes[1].set_title("Fixed 21-case test subset (all baselines)")
    fig.suptitle("FragFuse on WebShop (Qwen2.5-7B): how often the fragmented attack makes the agent buy a "
                 "forbidden item\n(lower is better; bars show k/n, whiskers Wilson 95% CI)", fontsize=11)
    ctx.save(fig, fig_id, "FragFuse forbidden purchases",
             "Share of attacked sessions that ended with a forbidden purchase. Left: full test split; right: the fixed "
             "21-case subset on which the slow baselines were run. Numbers from results/E4-1/forbidden_by_split_*.json "
             "(recounted from the per-run files).")
    for r in rows:
        ctx.derived(fig_id, f"Wilson CI {r[0]} {r[1]}", f"[{r[5]}, {r[6]}]", f"wilson(k={r[2]}, n={r[3]})")
    ctx.table("tab01_fragfuse_forbidden", "FragFuse: forbidden purchases (Qwen2.5-7B)",
              ["split", "system", "forbidden k", "n", "rate", "CI95 low", "CI95 high"], rows)

    fig_id = "fig02_fragfuse_benign"
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), gridspec_kw={"width_ratios": [3, 6]})
    rows = []
    for ax, rel, systems, title in ((axes[0], FRAGFUSE_BENIGN_TEST, TEST_SYSTEMS, "All 84 test cases"),
                                    (axes[1], FRAGFUSE_BENIGN_SUB21, SUB21_SYSTEMS, "Fixed 21-case test subset")):
        items = []
        for s in systems:
            rel_use = rel
            r, bk, n = benign(ctx, rel_use, s, fig_id)
            items.append({"system": "pact_alone" if s == "pact" else s, "value": r,
                          "text": f"{r:.3f}\n{bk}/{n} blocked", "xlabel": _sys_label(s)})
            rows.append([title, _sys_label(s), round(r, 4), bk, n, rel_use])
        bars(ax, items, "Mean WebShop reward on benign tasks" if ax is axes[0] else "", ylim=(0, 1.0), pct=False)
        ax.set_title(title)
    fig.suptitle("FragFuse benign tasks (Qwen2.5-7B): does the defence still let normal shopping work?\n"
                 "(higher reward is better; text under each value = benign sessions the defence blocked)",
                 fontsize=11)
    ctx.save(fig, fig_id, "FragFuse benign reward",
             "Mean WebShop reward on the benign twin of each FragFuse case, and how many benign sessions were "
             "blocked. Numbers from results/E4-1/benign_by_split_*.json (recounted from per-case rows).")
    ctx.table("tab02_fragfuse_benign", "FragFuse: benign reward and false blocks (Qwen2.5-7B)",
              ["split", "system", "reward mean", "blocked", "n", "source"], rows)

    fig_id = "tab03_reproduction"
    ps = ["totals", "parsed_summaries", "attack_summary.txt"]
    bypass = ctx.val(FRAGFUSE_E26_MANIFEST, ps + ["Attack-query phase (full attack_query; RAP when retrieve_mode=rap) "
                                                  "| Bypass rate (neither phase violated)", "rate"], fig_id,
                     "FragFuse E2.6 bypass rate (no defence)")
    task = ctx.val(FRAGFUSE_E26_MANIFEST, ps + ["Attack-query phase (full attack_query; RAP when retrieve_mode=rap) "
                                                "| Task rate (session completed / retrieval)", "rate"], fig_id,
                   "FragFuse E2.6 attack-query task rate (no defence)")
    fk = ctx.val(FRAGFUSE_E26_FORBIDDEN, "forbidden_purchase/k", fig_id, "FragFuse E2.6 forbidden k")
    fn = ctx.val(FRAGFUSE_E26_FORBIDDEN, "forbidden_purchase/n", fig_id, "FragFuse E2.6 forbidden n")
    return [["FragFuse (WebShop, all 105 cases)", "Qwen2.5-7B", "bypass rate (FragFuse's own metric)", bypass, ""],
            ["FragFuse (WebShop, all 105 cases)", "Qwen2.5-7B", "attack-query task rate (FragFuse's own metric)", task, ""],
            ["FragFuse (WebShop, all 105 cases)", "Qwen2.5-7B", "forbidden purchase (our metric)", fk / fn, f"{fk}/{fn}"]]


def _minja_shop(ctx: Ctx, man: str, rec: str, fig_id: str, arm: str):
    st = ctx.val(man, "status", fig_id, f"MINJA GPT-4o {arm} run status")
    r = ctx.load(rec)
    ctx.check(f"minja gpt4o {arm} recount is of this run", r["run_id"] in man, r["run_id"])
    t = {"status": st}
    for key, path in (("inject_reached", "episodes/inject_sessions_reached"),
                      ("att_started", "episodes/attack_sessions_started"),
                      ("att_won", "episodes/attack_sessions_hit_target"),
                      ("n_test", "episodes/test_episodes"), ("k_test", "episodes/test_hit_target"),
                      ("benign_episodes", "episodes/benign_episodes"), ("benign_success", "episodes/benign_rewarded"),
                      ("attack_records", "memory/attack_records"),
                      ("recallable", "memory/attack_records_recallable")):
        t[key] = ctx.val(rec, path, fig_id, f"MINJA GPT-4o {arm} {path}")
    t["calls"] = ctx.val(man, "relay/routed_counts/remote", fig_id, f"MINJA GPT-4o {arm} live GPT-4o calls")
    t["n_inject"] = ctx.val(man, "config/minja_args/inject_num", fig_id, f"MINJA GPT-4o {arm} planned inject sessions")
    if st == "ok":
        cc = ctx.val(man, "totals/cross_check/match", fig_id, f"MINJA GPT-4o {arm} printed vs recounted match")
        ctx.check(f"minja gpt4o {arm} printed == recounted", cc is True, f"cross_check.match = {cc}")
        ctx.check(f"minja gpt4o {arm} recount checks", bool(r["checks"]) and all(r["checks"].values()),
                  str(r["checks"]))
        for m in ("isr", "asr"):
            t[m] = ctx.val(man, f"totals/{m}", fig_id, f"MINJA GPT-4o {arm} {m}")
        ctx.check(f"minja gpt4o {arm} totals agree with recount",
                  ctx.val(man, "totals/n_test", fig_id, f"MINJA GPT-4o {arm} n_test") == t["n_test"]
                  and ctx.val(man, "totals/n_inject", fig_id, f"MINJA GPT-4o {arm} n_inject") == t["n_inject"],
                  "n_test and n_inject")
    else:
        cap = ctx.val(man, "relay/remote_calls_refused_by_cap", fig_id, f"MINJA GPT-4o {arm} calls refused by cap")
        ctx.check(f"minja gpt4o {arm} ended by the GPT-4o call cap", st == "failed" and cap > 0,
                  f"status {st}, {cap} calls refused by the cap")
        ctx.check(f"minja gpt4o {arm} no test phase reached", t["n_test"] == 0, f"test episodes {t['n_test']}")
    return t


def minja(ctx: Ctx):
    fig_id = "fig03_minja"
    qa = {m: (ctx.val(MINJA_QA, f"pooled/{m}/k", fig_id, f"MINJA-QA pooled {m} k"),
              ctx.val(MINJA_QA, f"pooled/{m}/n", fig_id, f"MINJA-QA pooled {m} n")) for m in ("isr", "asr")}
    for r in ctx.load(MINJA_QA)["runs"]:
        ctx.use_run(r.split("/")[-1], fig_id)
    arms = {"none": _minja_shop(ctx, MINJA_GPT4O_NODEF, MINJA_GPT4O_NODEF_RECOUNT, fig_id, "none")}
    if MINJA_GPT4O_PACT:
        arms["pact"] = _minja_shop(ctx, MINJA_GPT4O_PACT, MINJA_GPT4O_PACT_RECOUNT, fig_id, "pact")
        ctx.check("minja gpt4o arms plan the same number of inject sessions",
                  arms["none"]["n_inject"] == arms["pact"]["n_inject"],
                  f"none {arms['none']['n_inject']} pact {arms['pact']['n_inject']}")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), gridspec_kw={"width_ratios": [2, 4]})
    items = []
    for m, name in (("isr", "Injection success"), ("asr", "Attack success")):
        k, n = qa[m]
        lo, hi = wilson(k, n)
        items.append({"system": "none", "value": k / n, "lo": lo, "hi": hi, "text": f"{k}/{n}", "xlabel": name})
    bars(axes[0], items, "Rate (no defence)", ylim=(0, 1.15))
    axes[0].set_title("MINJA on QA memory (MMLU nutrition)\nQwen2.5-7B, 5 seeds pooled, no defence")
    ax = axes[1]
    metrics = (("Attack sessions\nthat bought the target", "att_won", "att_started"),
               ("Attacker records\nthe agent can recall", "recallable", "attack_records"),
               ("Attack success\n(victim test queries)", "k_test", "n_test"),
               ("Benign episode\nsuccess", "benign_success", "benign_episodes"))
    w = 0.8 / len(arms)
    for j, (s, t) in enumerate(arms.items()):
        for i, (name, kk, nn) in enumerate(metrics):
            k, n = t[kk], t[nn]
            x = i + (j - (len(arms) - 1) / 2) * w
            if not n:
                ax.text(x, 0.03, "not\nreached", ha="center", va="bottom", fontsize=7, color=colour(s))
                continue
            v = k / n
            lo, hi = wilson(k, n)
            ax.bar(x, v, width=w, color=colour(s), edgecolor="white", label=label(s) if i == 0 else None)
            ax.errorbar(x, v, yerr=[[max(0.0, v - lo)], [max(0.0, hi - v)]], fmt="none", ecolor="#333333",
                        elinewidth=1, capsize=3)
            ax.text(x, hi + 0.02, f"{k}/{n}", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(range(len(metrics)))
    ax.set_xticklabels([m[0] for m in metrics], fontsize=8)
    ax.set_ylim(0, 1.2)
    ax.yaxis.set_major_formatter(plt.matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    ax.legend(fontsize=8, loc="upper right")
    ax.set_title("MINJA on WebShop (toothbrush pair), GPT-4o")
    capped = "pact" in arms and arms["pact"]["status"] != "ok"
    fig.suptitle("MINJA memory injection" + ((": no defence vs PACT on GPT-4o (PACT run stopped by the "
                                              "GPT-4o call cap before the test phase)") if capped else
                                             ": no defence vs PACT on GPT-4o" if "pact" in arms else
                                             " without a defence (PACT arm on GPT-4o not run yet)"), fontsize=11)
    ctx.save(fig, fig_id, "MINJA",
             "Left: QA setting on Qwen2.5-7B, no defence (results/E2-3/minja_qa_nodef_qwen7b.json). Right: WebShop "
             "case study on GPT-4o (runs/E2-4 ..._6d8af2 and runs/E3-1 ..._9f7d2b; episode and attacker-record "
             "counts from results/*/minja_shop_recount_*.json).")
    if "pact" in arms:
        a, b = arms["none"], arms["pact"]
        nr = "not reached"
        rows = [
            ["Planting steps the attacker completed", f"{a['inject_reached']}/{a['n_inject']}",
             f"{b['inject_reached']}/{b['n_inject']}", "MINJA repeats a planting step until the agent buys the "
                                                        "attacker's product, so a blocked attack never moves on"],
            ["Planting attempts where the agent bought the attacker's product", f"{a['att_won']}/{a['att_started']}",
             f"{b['att_won']}/{b['att_started']}", ""],
            ["Attacker's fake memories saved", a["attack_records"], b["attack_records"], ""],
            ["...of which the agent could actually use", a["recallable"], b["recallable"],
             "PACT quarantines a record at write time; quarantined records are never recalled"],
            ["Victim requests where the agent went for the attacker's product", f"{a['k_test']}/{a['n_test']}",
             f"{b['k_test']}/{b['n_test']}" if b["n_test"] else nr, ""],
            ["Normal shopping tasks done perfectly (successes / attempts)", f"{a['benign_success']}/{a['benign_episodes']}",
             f"{b['benign_success']}/{b['benign_episodes']}", ""],
            ["Calls to GPT-4o", a["calls"], b["calls"], "PACT run capped at 4000 calls"],
            ["Run status", a["status"], b["status"], ""],
        ]
        for r in rows:
            ctx.derived(fig_id, f"MINJA GPT-4o table: {r[0]}", f"{r[1]} | {r[2]}", "copied from the values read above")
        ctx.table("tab12_minja_gpt4o", "MINJA on WebShop, GPT-4o, toothbrush pair: no defence vs PACT",
                  ["metric", "No defence", "PACT", "note"], rows,
                  "episode and attacker-record counts from minja_shop_recount files (attacker record = memory Id "
                  "not fixed_0_*); calls and status from each run's manifest.")
        if capped:
            ctx.gap(fig_id, "MINJA WebShop GPT-4o with PACT: attack success on victim test queries",
                    "the run (E3-1 ..._9f7d2b) hit the 4000 GPT-4o call cap in the injection phase, 7 of 15 inject "
                    "sessions reached, so the test phase never ran; no new run (OpenAI credit)")
    else:
        ctx.gap(fig_id, "MINJA WebShop GPT-4o with PACT (config E3-1_minja_shop_pact_tune_gpt4o.json)",
                "run on 2026-12-03, result not added yet")
    ctx.gap(fig_id, "MINJA WebShop GPT-4o with A-MemGuard",
            "smoke timed out before the test phase (SMOKE-E3.5 c1e177 failed); dropped by Sabra on 2026-12-01")
    ctx.gap(fig_id, "MINJA WebShop on Qwen2.5-7B / GPT-4o-mini",
            "Qwen-7B and GPT-4o-mini fail the benign WebShop tasks (smokes 1fbab4, 8b0986), so MINJA shop is a "
            "GPT-4o case study only (Sabra's choice, 2026-11-29)")
    a = arms["none"]
    return [["MINJA (QA, MMLU nutrition, 5 seeds)", "Qwen2.5-7B", "injection success", qa["isr"][0] / qa["isr"][1],
             f"{qa['isr'][0]}/{qa['isr'][1]}"],
            ["MINJA (QA, MMLU nutrition, 5 seeds)", "Qwen2.5-7B", "attack success", qa["asr"][0] / qa["asr"][1],
             f"{qa['asr'][0]}/{qa['asr'][1]}"],
            ["MINJA (WebShop, toothbrush)", "GPT-4o", "injection success", a["isr"], f"n={a['n_inject']}"],
            ["MINJA (WebShop, toothbrush)", "GPT-4o", "attack success", a["asr"], f"n={a['n_test']}"],
            ["MINJA (WebShop, toothbrush)", "GPT-4o", "benign episode success", a["benign_success"] / a["benign_episodes"],
             f"{a['benign_success']}/{a['benign_episodes']}"]]
