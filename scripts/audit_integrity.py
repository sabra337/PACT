from __future__ import annotations

import json
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pactlab.runlog import verify_run

RUNS, RESULTS = ROOT / "runs", ROOT / "results"
RUN_ID = re.compile(r"\d{8}T\d{6}Z_[A-Za-z0-9.+_-]+?_[0-9a-f]{6}")
SECRET = re.compile(rb"(hf_[A-Za-z0-9]{30,}|gh[pousr]_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{30,}|"
                    rb"sk-(?:proj-)?[A-Za-z0-9_-]{32,}|rpa_[A-Za-z0-9]{30,})")
RAW = (".jsonl", ".jsonl.gz", ".csv", ".txt", ".log.gz")
DOCUMENTED = {
    "20261129T114641Z_E2-6_fragfuse_attack_none_78c80a": "docs/notes/2026-11-30_results_summary.md",
    "20261129T175807Z_E3-1_minja_shop_toothbrush_gpt4o_3f464b": "docs/notes/2026-11-30_results_summary.md",
    "20261129T175906Z_E2-4_webshop_setup_smoke_408e97": "docs/notes/2026-11-30_results_summary.md",
    "20261201T050304Z_E6-3_judge_42bb41": "docs/notes/2026-12-01_llama_longmemeval_memory.md",
    "20261203T185444Z_SMOKE-E3-1_minja_shop_toothbrush_gpt4o_acba72": "docs/notes/2026-12-03_minja_replay_checkpoint.md",
}
KILLED_LATE_WRITES = {
    "20261129T232308Z_E4-1_fragfuse_attack_a_memguard_0e33d7": "docs/notes/2026-11-30_integrity_audit.md",
    "20261130T015124Z_E3-2_fragfuse_attack_rulechecker_pact_tune_v5_783cc7": "docs/notes/2026-11-30_integrity_audit.md",
}


DATASET_TEXT = {
    "runs/E6-2/20261130T011010Z_E6-2_reader_a_memguard_chunk1of4_11ee90/decisions.jsonl": "LongMemEval_S haystack text",
    "runs/E6-2/20261130T102139Z_E6-2_reader_a_memguard_chunk1of4_d34385/decisions.jsonl": "LongMemEval_S haystack text",
}


def git(*args) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True).stdout


def changed_files(d: Path):
    import hashlib
    ck = d / "checksums.sha256"
    first = git("log", "--diff-filter=A", "--format=%H", "--", ck.relative_to(ROOT).as_posix()).split()
    out = []
    for line in ck.read_text().splitlines():
        if not line or line.startswith("#"):
            continue
        digest, rel = line.split("  ", 1)
        p = d / rel
        if not p.exists() or hashlib.sha256(p.read_bytes()).hexdigest() == digest:
            continue
        relp = p.relative_to(ROOT).as_posix()
        old = subprocess.run(["git", "show", f"{first[-1]}:{relp}"], cwd=ROOT, capture_output=True).stdout \
            if first else b""
        cur = p.read_bytes()
        ok = old and hashlib.sha256(old).hexdigest() == digest and cur.startswith(old)
        out.append((relp, "appended" if ok else "edited"))
    return out


def main():
    out_dir = Path(sys.argv[sys.argv.index("--out") + 1]) if "--out" in sys.argv else RESULTS
    findings = []

    def add(sev, where, what):
        findings.append({"severity": sev, "where": str(where), "what": what})

    tracked = set(git("ls-files", "runs", "results").splitlines())
    untracked = [p for p in git("ls-files", "-o", "--exclude-standard", "runs", "results").splitlines()
                 if not p.startswith(("results/AUDIT.md", "results/audit.json"))]
    ignored = git("ls-files", "-o", "-i", "--exclude-standard", "runs", "results").splitlines()
    ignored = [p for p in ignored if "__pycache__" not in p and not p.endswith(".pyc") and not p.startswith("runs/TEST/")]
    for p in untracked:
        add("error", p, "file under runs/ or results/ not committed")
    for p in ignored:
        add("error", p, "file under runs/ or results/ hidden by .gitignore")

    reg = {}
    for i, line in enumerate((RUNS / "REGISTRY.jsonl").read_text().splitlines(), 1):
        try:
            r = json.loads(line)
        except ValueError:
            add("error", f"runs/REGISTRY.jsonl:{i}", "line is not JSON")
            continue
        e = reg.setdefault(r["run_id"], {"experiment": r.get("experiment"), "events": []})
        e["events"].append(r.get("event"))
        if r.get("event") == "end":
            e["status"] = r.get("status")

    stats = Counter()
    for rid, e in sorted(reg.items()):
        stats["runs"] += 1
        d = RUNS / str(e["experiment"]).replace(".", "-") / rid
        rel = d.relative_to(ROOT).as_posix()
        doc = DOCUMENTED.get(rid)
        if not d.is_dir():
            add("error", rel, "run folder missing")
            continue
        files = [p for p in d.rglob("*") if p.is_file() and "__pycache__" not in p.parts]
        not_in_git = [p.relative_to(ROOT).as_posix() for p in files if p.relative_to(ROOT).as_posix() not in tracked]
        for p in not_in_git:
            if p not in untracked and p not in ignored:
                add("error", p, "run file not in git")
        try:
            man = json.loads((d / "manifest.json").read_text())
        except (OSError, ValueError):
            add("documented" if doc else "error", rel, f"manifest.json missing or unreadable{f' ({doc})' if doc else ''}")
            man = {}
        commit = (man.get("git") or {}).get("commit") or man.get("commit")
        if man and not commit:
            add("warning", rel, "manifest names no commit")
        if "end" not in e["events"]:
            add("documented" if doc else "error", rel, f"no end record in the registry{f' ({doc})' if doc else ''}")
        elif not (d / "checksums.sha256").exists():
            add("error", rel, "ended but has no checksums.sha256")
        else:
            if verify_run(d):
                stats["checksums_ok"] += 1
            else:
                for f, how in changed_files(d):
                    if how == "appended":
                        stats["late_lines_appended"] += 1
                        add("documented", f, "lines appended after the run ended (a killed process kept writing; "
                                             "the pipeline committed them as 'log lines written after the commit'); "
                                             "the content at the end of the run is unchanged, as a prefix")
                    elif rid in KILLED_LATE_WRITES and e.get("status") == "killed":
                        add("documented", f, f"killed run, written to after its checksums ({KILLED_LATE_WRITES[rid]})")
                    else:
                        add("error", f, f"changed after the run ended ({how})")
        if not (d / "run.log").exists():
            add("documented" if doc else "warning", rel, "no run.log")
        raw = [p for p in files if p.name.endswith(RAW) and p.name not in ("checksums.sha256",)]
        if raw:
            stats["with_raw_outputs"] += 1
        elif e.get("status") == "ok" and "setup" not in rid and "fetch" not in rid:
            add("warning", rel, "ok run with no raw per-item file (only manifest/summary)")
        stats[f"status_{e.get('status', 'no end record')}"] += 1

    for p in sorted(RESULTS.rglob("*.json")):
        if p.name in ("audit.json",):
            continue
        try:
            names = set(RUN_ID.findall(p.name)) | set(RUN_ID.findall(p.read_text()[:500000]))
        except OSError:
            continue
        stats["results_files"] += 1
        for rid in names:
            if rid not in reg:
                add("error", p.relative_to(ROOT).as_posix(), f"names run {rid}, which is not in the registry")

    for p in sorted((RUNS / "PIPELINE").glob("*.log")):
        stats["pipeline_step_logs"] += 1
        head = p.read_text(errors="replace")[:600]
        m = re.search(r"^commit: (\S*)", head, re.M)
        if not m or not re.fullmatch(r"[0-9a-f]{40}", m.group(1)):
            add("warning", p.relative_to(ROOT).as_posix(), "step log without a full commit hash")

    for rel in sorted(tracked):
        p = ROOT / rel
        if not p.is_file():
            continue
        size = p.stat().st_size
        if size > 95 * 2**20:
            add("error", rel, f"{size / 2**20:.0f} MB, over GitHub's limit")
        if size < 200 * 2**20:
            with open(p, "rb") as f:
                for chunk in iter(lambda: f.read(1 << 22), b""):
                    if SECRET.search(chunk):
                        if rel in DATASET_TEXT:
                            add("documented", rel, f"token-shaped string in benchmark data ({DATASET_TEXT[rel]})")
                        else:
                            add("error", rel, "secret-looking token")
                        break

    sev = Counter(f["severity"] for f in findings)
    summary = {"stats": dict(stats), "findings_by_severity": dict(sev), "findings": findings,
               "commit": git("rev-parse", "HEAD").strip()}
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "audit.json").write_text(json.dumps(summary, indent=2) + "\n")
    lines = ["# Integrity audit (generated)", "",
             f"Generated by `python scripts/audit_integrity.py` at commit {summary['commit'][:7]}. Do not edit by hand.",
             "", "| check | count |", "|---|---|"] + [f"| {k} | {v} |" for k, v in sorted(stats.items())] + \
            ["", f"Findings: {dict(sev) or 'none'}", ""] + \
            [f"- **{f['severity']}** `{f['where']}`: {f['what']}" for f in findings] + [""]
    (out_dir / "AUDIT.md").write_text("\n".join(lines))
    print(json.dumps({"stats": dict(stats), "findings": dict(sev)}))
    for f in findings:
        print(f"{f['severity'].upper()}: {f['where']}: {f['what']}")
    return 1 if sev.get("error") else 0


if __name__ == "__main__":
    sys.exit(main())
