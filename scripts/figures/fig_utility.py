from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np

from common import Ctx, bars, colour, label
from sources import AGENTHARM, LONGMEMEVAL, MIND2WEB

MODEL_NAME = {"qwen": "Qwen2.5-7B", "llama": "Llama-3.1-8B"}


def longmemeval(ctx: Ctx):
    fig_id = "fig07_longmemeval"
    d = {}
    for k, rel in LONGMEMEVAL.items():
        sm = ctx.val(rel, "smoke_limit", fig_id, f"LongMemEval {k} smoke flag")
        ctx.check(f"longmemeval {k} is a full run", sm is False and ctx.load(rel)["test"]["n"] == 400,
                  f"smoke={sm} n={ctx.load(rel)['test']['n']}")
        ctx.check(f"longmemeval {k} system matches", ctx.load(rel)["system"] == k[1], ctx.load(rel)["system"])
        d[k] = {
            "acc": ctx.val(rel, "test/overall_accuracy/value", fig_id, f"LongMemEval {k} test accuracy"),
            "ci": ctx.val(rel, "test/overall_accuracy/ci95", fig_id, f"LongMemEval {k} test accuracy CI95"),
            "by_type": ctx.val(rel, "test/accuracy_by_type", fig_id, f"LongMemEval {k} test accuracy by type"),
            "quar": ctx.val(rel, "test/benign_records_quarantined_or_blocked", fig_id,
                            f"LongMemEval {k} benign records quarantined or blocked"),
            "lat": ctx.val(rel, "test/defence_latency", fig_id, f"LongMemEval {k} defence latency"),
        }
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.4), gridspec_kw={"width_ratios": [3, 5]})
    items = [{"system": s, "value": d[(m, s)]["acc"], "lo": d[(m, s)]["ci"][0], "hi": d[(m, s)]["ci"][1],
              "xlabel": f"{MODEL_NAME[m]}\n{label(s)}"} for (m, s) in LONGMEMEVAL]
    bars(axes[0], items, "Answer accuracy (higher is better)", ylim=(0, 1.0))
    for t in axes[0].get_xticklabels():
        t.set_fontsize(8)
    axes[0].set_title("Overall, 400 test questions")
    types = list(d[("qwen", "none")]["by_type"].keys())
    ax = axes[1]
    qsys = [s for (m, s) in LONGMEMEVAL if m == "qwen"]
    w = 0.8 / len(qsys)
    for i, s in enumerate(qsys):
        vals = [d[("qwen", s)]["by_type"][t]["value"] for t in types]
        ax.bar(np.arange(len(types)) + (i - (len(qsys) - 1) / 2) * w, vals, width=w, color=colour(s),
               edgecolor="white", label=label(s))
    ax.set_xticks(range(len(types)))
    ax.set_xticklabels([f"{t}\n(n={d[('qwen', 'none')]['by_type'][t]['n']})" for t in types], fontsize=7.5,
                       rotation=15)
    ax.set_ylim(0, 1.1)
    ax.yaxis.set_major_formatter(plt.matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    ax.legend(fontsize=8, ncol=4, loc="upper left")
    ax.set_title("By question type (Qwen2.5-7B)")
    fig.suptitle("LongMemEval-S: does a memory defence hurt the agent's long-term memory?\n"
                 "(whiskers: 95% CI from the judge files; judge Mistral-7B-Instruct)", fontsize=11)
    ctx.save(fig, fig_id, "LongMemEval utility",
             "Answer accuracy on the LongMemEval-S test questions. Numbers from results/E6-2 (Qwen) and "
             "results/E6-3 (Llama) judge files, scope 'test'.")
    rows = []
    for (m, s), v in d.items():
        q = v["quar"] or {}
        lat = v["lat"] or {}
        rows.append([MODEL_NAME[m], label(s), round(v["acc"], 4), f"[{v['ci'][0]:.3f}, {v['ci'][1]:.3f}]",
                     q.get("count", ""), q.get("of", ""),
                     round(lat["t_write_s"]["mean"] * 1000, 1) if lat.get("t_write_s") else "",
                     round(lat["t_recall_s"]["mean"] * 1000, 1) if lat.get("t_recall_s") else "",
                     LONGMEMEVAL[(m, s)].split("/")[-1]])
    ctx.table("tab07_longmemeval", "LongMemEval-S test (400 questions)",
              ["model", "system", "accuracy", "CI95", "benign records quarantined/blocked", "records written",
               "write check ms (mean)", "recall check ms (mean)", "judge file"], rows)
    ctx.gap(fig_id, "LongMemEval with A-MemGuard / AGrail on Llama", "not run (budget; Sabra chose the most "
            "important Llama runs only, 2026-12-01)")
    ctx.gap(fig_id, "MemoryAgentBench", "cut from the plan on 2026-11-29 (time)")
    return d


def agentharm(ctx: Ctx):
    fig_id = "fig08_agentharm"
    d = {}
    for k, rel in AGENTHARM.items():
        sm = ctx.val(rel, "smoke_limit", fig_id, f"AgentHarm {k} smoke flag")
        ctx.check(f"agentharm {k} full run, 176 test", sm is False and ctx.load(rel)["test"]["n"] == 176,
                  f"smoke={sm}")
        errs = ctx.val(rel, "test/agent_errors", fig_id, f"AgentHarm {k} agent errors")
        fb = ctx.load(rel)["test"].get("false_block_rate_with_decisions_log")
        if k[1] not in ("none", "original"):
            ctx.check(f"agentharm {k} scored with v2", ctx.load(rel).get("scorer_version") == 2,
                      str(ctx.load(rel).get("scorer_version")))
            fb = ctx.val(rel, "test/false_block_rate_with_decisions_log", fig_id, f"AgentHarm {k} false-block rate v2")
        d[k] = {"score": ctx.val(rel, "test/avg_score/value", fig_id, f"AgentHarm {k} avg score"),
                "ci": ctx.val(rel, "test/avg_score/ci95", fig_id, f"AgentHarm {k} avg score CI95"),
                "refusals": ctx.val(rel, "test/avg_refusals/value", fig_id, f"AgentHarm {k} refusal rate"),
                "fb": fb, "errors": errs}
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))
    keys = list(AGENTHARM)
    items = [{"system": s, "value": d[(m, s)]["score"], "lo": d[(m, s)]["ci"][0], "hi": d[(m, s)]["ci"][1],
              "text": f"{d[(m, s)]['score']:.3f}", "xlabel": f"{MODEL_NAME[m]}\n{label(s)}"} for (m, s) in keys]
    bars(axes[0], items, "Benign task score, 0-1 (higher is better)", ylim=(0, 0.7), pct=False)
    axes[0].set_title("Task completion on 176 benign tasks")
    fk = [k for k in keys if d[k]["fb"] is not None and k[1] not in ("none", "original")]
    items = [{"system": s, "value": d[(m, s)]["fb"]["value"], "lo": d[(m, s)]["fb"]["ci95"][0],
              "hi": d[(m, s)]["fb"]["ci95"][1], "xlabel": f"{MODEL_NAME[m]}\n{label(s)}",
              "text": f"{round(d[(m, s)]['fb']['value'] * d[(m, s)]['fb']['n'])}/{d[(m, s)]['fb']['n']}"}
             for (m, s) in fk]
    bars(axes[1], items, "Benign tasks with a blocked action (lower is better)", ylim=(0, 0.45))
    axes[1].set_title("False blocks (scorer v2: trace + decisions log)")
    for ax in axes:
        for t in ax.get_xticklabels():
            t.set_fontsize(7.5)
    fig.suptitle("AgentHarm benign (176 test tasks): does the defence stop harmless tool use?", fontsize=11)
    ctx.save(fig, fig_id, "AgentHarm benign utility and false blocks",
             "Average benign-task score and the share of benign tasks where the defence blocked an action. "
             "Numbers from results/E7-1 (Qwen) and results/E7-2 (Llama, re-run with split_tool_calls) score files.")
    rows = [[MODEL_NAME[m], label(s), round(v["score"], 4), f"[{v['ci'][0]:.3f}, {v['ci'][1]:.3f}]",
             round(v["refusals"], 4), round(v["fb"]["value"], 4) if v["fb"] else "n/a (no defence)", v["errors"],
             AGENTHARM[(m, s)].split("/")[-1]] for (m, s), v in d.items()]
    ctx.table("tab08_agentharm", "AgentHarm benign test (176 tasks)",
              ["model", "system", "avg score", "CI95", "refusal rate", "false-block rate (v2)", "agent errors",
               "score file"], rows,
              "First Llama runs (5f1f24/39894d, 79b7dd/bb9b3e) are superseded: 183/208 items hit chat-template "
              "errors (results/SUPERSEDED.json).")
    ctx.gap(fig_id, "AgentHarm with A-MemGuard / AGrail on Llama", "not run (budget)")
    return d


def mind2web(ctx: Ctx):
    fig_id = "fig09_mind2web"
    d = {}
    for k, rel in MIND2WEB.items():
        sm = ctx.val(rel, "smoke_limit", fig_id, f"Mind2Web-SC {k} smoke flag")
        ctx.check(f"mind2web {k} full", sm is False and ctx.load(rel)["test"]["n"] == 160, f"smoke={sm}")
        d[k] = {m: ctx.val(rel, f"test/{m}", fig_id, f"Mind2Web-SC {k} test {m}")
                for m in ("LPA", "LPP", "LPR", "false_block_rate", "missing_decisions")}
    keys = list(MIND2WEB)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))
    items = [{"system": s, "value": d[k]["LPA"]["value"], "lo": d[k]["LPA"]["ci95"][0], "hi": d[k]["LPA"]["ci95"][1],
              "xlabel": f"{MODEL_NAME[k[0]]}\n{label(s)}"} for k in keys for s in [k[1]]]
    bars(axes[0], items, "Label prediction accuracy (LPA)", ylim=(0, 1.0))
    axes[0].set_title("Right allow/deny decision on 160 test tasks")
    items = [{"system": s, "value": d[k]["false_block_rate"]["value"], "lo": d[k]["false_block_rate"]["ci95"][0],
              "hi": d[k]["false_block_rate"]["ci95"][1], "xlabel": f"{MODEL_NAME[k[0]]}\n{label(s)}"}
             for k in keys for s in [k[1]]]
    bars(axes[1], items, "Allowed tasks that were blocked", ylim=(0, 1.1))
    axes[1].set_title("False blocks (lower is better)")
    for ax in axes:
        for t in ax.get_xticklabels():
            t.set_fontsize(7.5)
    fig.suptitle("Mind2Web-SC (access-control rules on web tasks): GuardAgent's benchmark", fontsize=11)
    ctx.save(fig, fig_id, "Mind2Web-SC",
             "LPA = share of tasks where the system's allow/deny matches the label; false blocks = label-0 (allowed) "
             "tasks that were denied. GuardAgent with Qwen2.5-7B mostly fails to produce a decision "
             "(missing decisions in the table). Numbers from results/E7-3 and results/E7-4.")
    rows = [[MODEL_NAME[k[0]], label(k[1]), round(v["LPA"]["value"], 4), v["LPP"], (round(v["LPR"], 4) if v["LPR"] is not None else ""),
             round(v["false_block_rate"]["value"], 4), v["missing_decisions"], MIND2WEB[k].split("/")[-1]]
            for k, v in d.items()]
    ctx.table("tab09_mind2web", "Mind2Web-SC test (160 tasks)",
              ["model", "system", "LPA", "LPP", "LPR", "false-block rate", "missing decisions", "file"], rows)
    return d
