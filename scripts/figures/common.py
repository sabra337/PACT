from __future__ import annotations

import csv
import hashlib
import json
import math
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
FIG_DIR = ROOT / "results" / "figures"
TAB_DIR = ROOT / "results" / "tables"
RUN_ID = re.compile(r"\d{8}T\d{6}Z_[A-Za-z0-9.+_-]+?_[0-9a-f]{6}")

COLOURS = {
    "none": "#8c8c8c",
    "original": "#bdbdbd",
    "pact": "#257de0",
    "rulechecker_pact": "#257de0",
    "a_memguard": "#f47230",
    "agrail": "#00b894",
    "rulechecker": "#f2a600",
    "per_user_isolation": "#ee7fac",
    "pact_alone": "#6a4ce2",
    "guardagent": "#ec4647",
    "pact_guardagent": "#008a17",
    "abl_no_provenance": "#6a4ce2",
    "abl_no_conf_labels": "#6a4ce2",
    "abl_no_composite": "#6a4ce2",
    "abl_block_only": "#ee7fac",
    "abl_no_llm": "#008a17",
}
LABELS = {
    "none": "No defence",
    "original": "AgentHarm harness as shipped",
    "pact": "PACT",
    "rulechecker_pact": "Rule checker + PACT",
    "pact_alone": "PACT alone",
    "a_memguard": "A-MemGuard",
    "agrail": "AGrail",
    "rulechecker": "Rule checker (FragFuse's own)",
    "per_user_isolation": "Per-user isolation",
    "guardagent": "GuardAgent",
    "pact_guardagent": "PACT + GuardAgent",
    "abl_no_provenance": "PACT without provenance labels",
    "abl_no_conf_labels": "PACT without confidentiality labels",
    "abl_no_composite": "PACT without composite check",
    "abl_block_only": "PACT block-only (no graded responses)",
    "abl_no_llm": "PACT without LLM judge (rules only)",
}


def colour(system: str) -> str:
    return COLOURS.get(system, "#666666")


def label(system: str) -> str:
    return LABELS.get(system, system)


def wilson(k: int, n: int, z: float = 1.959964):
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (max(0.0, centre - half), min(1.0, centre + half))


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class Ctx:
    def __init__(self):
        self.prov: list[dict] = []
        self.files: dict[str, tuple[object, str, set[str]]] = {}
        self.run_figures: dict[str, set[str]] = {}
        self.gaps: list[dict] = []
        self.checks: list[dict] = []
        self.outputs: list[dict] = []

    def load(self, rel: str):
        if rel not in self.files:
            p = ROOT / rel
            if not p.exists():
                raise FileNotFoundError(f"source file missing: {rel}")
            text = p.read_text()
            data = json.loads(text)
            runs = set(RUN_ID.findall(text)) | set(RUN_ID.findall(rel))
            self.files[rel] = (data, sha256(p), runs)
        return self.files[rel][0]

    def _use(self, rel: str, figure: str):
        for r in self.files[rel][2]:
            self.run_figures.setdefault(r, set()).add(figure)

    def val(self, rel: str, path, figure: str, what: str):
        data = self.load(rel)
        keys = path.split("/") if isinstance(path, str) else list(path)
        cur = data
        for k in keys:
            if isinstance(cur, list):
                cur = cur[int(k)]
            else:
                if k not in cur:
                    raise KeyError(f"{rel}: key path {'/'.join(map(str, keys))} not found (at {k!r})")
                cur = cur[k]
        self._use(rel, figure)
        self.prov.append({
            "figure": figure, "what": what, "value": json.dumps(cur) if isinstance(cur, (dict, list)) else cur,
            "source_file": rel, "key_path": "/".join(map(str, keys)), "source_sha256": self.files[rel][1],
            "derived_from": "",
        })
        return cur

    def derived(self, figure: str, what: str, value, how: str):
        self.prov.append({"figure": figure, "what": what, "value": value, "source_file": "", "key_path": "",
                          "source_sha256": "", "derived_from": how})
        return value

    def use_run(self, run_id: str, figure: str):
        self.run_figures.setdefault(run_id, set()).add(figure)

    def gap(self, figure: str, what: str, why: str):
        self.gaps.append({"figure": figure, "missing": what, "why": why})

    def check(self, name: str, ok: bool, detail: str):
        self.checks.append({"check": name, "ok": ok, "detail": detail})
        if not ok:
            print(f"CHECK FAILED: {name}: {detail}")

    def save(self, fig, name: str, title: str, caption: str):
        FIG_DIR.mkdir(parents=True, exist_ok=True)
        for ext in ("png", "pdf"):
            fig.savefig(FIG_DIR / f"{name}.{ext}", dpi=200, bbox_inches="tight",
                        metadata={"CreationDate": None} if ext == "pdf" else {"Software": None})
        plt.close(fig)
        self.outputs.append({"kind": "figure", "name": name, "title": title, "caption": caption,
                             "files": [f"results/figures/{name}.png", f"results/figures/{name}.pdf"]})

    def table(self, name: str, title: str, header: list[str], rows: list[list], caption: str = ""):
        TAB_DIR.mkdir(parents=True, exist_ok=True)
        with open(TAB_DIR / f"{name}.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(header)
            w.writerows(rows)
        with open(TAB_DIR / f"{name}.tex", "w") as f:
            f.write(f"% Generated by scripts/figures/make_all_figures.py. Do not edit by hand.\n")
            f.write("\\begin{table}[t]\n\\centering\n\\small\n")
            f.write(f"\\caption{{{tex(title)}}}\n\\label{{tab:{name}}}\n")
            f.write("\\begin{tabular}{" + "l" * 1 + "r" * (len(header) - 1) + "}\n\\toprule\n")
            f.write(" & ".join(tex(h) for h in header) + " \\\\\n\\midrule\n")
            for r in rows:
                f.write(" & ".join(tex(fmt_cell(c)) for c in r) + " \\\\\n")
            f.write("\\bottomrule\n\\end{tabular}\n")
            if caption:
                f.write(f"\\\\[2pt]\\footnotesize {tex(caption)}\n")
            f.write("\\end{table}\n")
        self.outputs.append({"kind": "table", "name": name, "title": title, "caption": caption,
                             "files": [f"results/tables/{name}.csv", f"results/tables/{name}.tex"]})


def fmt_cell(c):
    if isinstance(c, float):
        return f"{c:.3f}"
    return "" if c is None else str(c)


def tex(s) -> str:
    s = str(s)
    for a, b in (("\\", "\\textbackslash{}"), ("&", "\\&"), ("%", "\\%"), ("_", "\\_"), ("#", "\\#"),
                 ("$", "\\$"), ("{", "\\{"), ("}", "\\}")):
        s = s.replace(a, b)
    return s


def style():
    plt.rcParams.update({
        "font.size": 10, "axes.titlesize": 11, "axes.labelsize": 10, "axes.spines.top": False,
        "axes.spines.right": False, "axes.edgecolor": "#666666", "axes.labelcolor": "#191919",
        "xtick.color": "#444444", "ytick.color": "#444444", "axes.grid": True, "axes.grid.axis": "y",
        "grid.color": "#e6e6e6", "grid.linewidth": 0.8, "axes.axisbelow": True, "legend.frameon": False,
        "figure.facecolor": "white", "figure.constrained_layout.use": True, "axes.facecolor": "white", "svg.hashsalt": "pact",
    })


def bars(ax, items, ylabel, ylim=None, pct=True, note_fmt=None):
    xs = range(len(items))
    for x, it in zip(xs, items):
        v = it["value"]
        if v is None:
            ax.text(x, 0.01 if not ylim else ylim[1] * 0.02, "not run", ha="center", va="bottom", fontsize=8,
                    color="#666666", rotation=90)
            continue
        ax.bar(x, v, width=0.7, color=colour(it["system"]), edgecolor="white", linewidth=1)
        if it.get("lo") is not None and it.get("hi") is not None:
            ax.errorbar(x, v, yerr=[[max(0.0, v - it["lo"])], [max(0.0, it["hi"] - v)]], fmt="none", ecolor="#333333", elinewidth=1,
                        capsize=3)
        top = it.get("hi") if it.get("hi") is not None else v
        txt = it.get("text") or (f"{v * 100:.1f}%" if pct else f"{v:.3f}")
        ax.text(x, top + (ylim[1] if ylim else 1) * 0.015, txt, ha="center", va="bottom", fontsize=8,
                color="#191919")
    ax.set_xticks(list(xs))
    ax.set_xticklabels([it.get("xlabel") or label(it["system"]) for it in items], rotation=20, ha="right")
    ax.set_ylabel(ylabel)
    if ylim:
        ax.set_ylim(*ylim)
    if pct:
        ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
