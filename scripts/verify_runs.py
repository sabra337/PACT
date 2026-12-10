import argparse
import gzip
import hashlib
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNS, RESULTS = ROOT / "runs", ROOT / "results"
SECRET = re.compile(rb"(hf_[A-Za-z0-9]{30,}|gh[pousr]_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{30,}|"
                    rb"sk-(?:proj-)?[A-Za-z0-9_-]{32,}|rpa_[A-Za-z0-9]{30,})")
DATASET_STRINGS = {
    "18788fdc9ebac4dfa0013f053a0b7a27bc028837509ba1d68aff9ab1c9dbe190",
    "19a6800b8f5e3e73c2931368cf3f6f19da425bda9b510e0a3ab940497ea34a30",
    "66c053d2df59d265407f8e13c37813c473e16a575d82e0f59db32242cde78f55",
}
LATE_WRITES = {
    "20261129T232308Z_E4-1_fragfuse_attack_a_memguard_0e33d7": "stopped on purpose; its child process wrote after the checksums",
    "20261130T015124Z_E3-2_fragfuse_attack_rulechecker_pact_tune_v5_783cc7": "stopped on purpose; its child process wrote after the checksums",
}


def sha256_of(path: Path, gz: bool = False) -> str:
    h = hashlib.sha256()
    with (gzip.open(path, "rb") if gz else open(path, "rb")) as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def check_run(d: Path):
    ok, missing, changed = 0, [], []
    for line in (d / "checksums.sha256").read_text().splitlines():
        if not line or line.startswith("#"):
            continue
        digest, rel = line.split("  ", 1)
        if "__pycache__/" in rel:
            continue
        p = d / rel
        gz = p.with_name(p.name + ".gz")
        if p.exists():
            got = sha256_of(p)
        elif gz.exists():
            got = sha256_of(gz, gz=True)
        else:
            missing.append(rel)
            continue
        if got == digest:
            ok += 1
        else:
            changed.append(rel)
    return ok, missing, changed


def registry():
    runs = {}
    for line in (RUNS / "REGISTRY.jsonl").read_text().splitlines():
        r = json.loads(line)
        e = runs.setdefault(r["run_id"], {"experiment": r.get("experiment")})
        if r.get("event") == "end":
            e["status"] = r.get("status")
    return runs


def main():
    ap = argparse.ArgumentParser(description="Check run folders against their checksums and scan for secrets.")
    ap.add_argument("--require-all", action="store_true",
                    help="fail when a run in the registry or a file in a checksum list is absent (after fetch_runs.py)")
    a = ap.parse_args()
    reg = registry()
    present = {p.parent.name: p.parent for p in RUNS.glob("*/*/manifest.json")}
    n_ok = n_files = 0
    absent_runs = sorted(set(reg) - set(present))
    missing_files, changed_files, no_checksums, late = [], [], [], []
    for rid, d in sorted(present.items()):
        if not (d / "checksums.sha256").exists():
            no_checksums.append(rid)
            continue
        ok, missing, changed = check_run(d)
        n_files += ok
        missing_files += [f"{d.relative_to(ROOT)}/{m}" for m in missing]
        if rid in LATE_WRITES:
            late += [f"{d.relative_to(ROOT)}/{c} ({LATE_WRITES[rid]})" for c in changed]
            changed = []
        changed_files += [f"{d.relative_to(ROOT)}/{c}" for c in changed]
        n_ok += not changed
    secrets, big = [], []
    for base in (RUNS, RESULTS):
        for p in base.rglob("*"):
            if not p.is_file():
                continue
            rel = p.relative_to(ROOT).as_posix()
            if p.stat().st_size > 95 * 1024 * 1024:
                big.append(rel)
            data = p.read_bytes()
            if p.suffix == ".gz":
                try:
                    data = gzip.decompress(data)
                except (OSError, EOFError):
                    pass
            hits = {m.group(0) for m in SECRET.finditer(data)}
            if any(hashlib.sha256(h).hexdigest() not in DATASET_STRINGS for h in hits):
                secrets.append(rel)
    print(f"runs in registry: {len(reg)}; run folders present: {len(present)}; absent (in the raw archive): {len(absent_runs)}")
    print(f"run folders whose present files all match their checksums: {n_ok}/{len(present) - len(no_checksums)}"
          f" ({n_files} files checked)")
    print(f"files listed in checksums but not present (in the raw archive): {len(missing_files)}")
    print(f"runs without checksums (stopped before the end of the run): {len(no_checksums)}")
    for r in late:
        print(f"KNOWN LATE WRITE: {r}")
    for title, rows in (("CHANGED", changed_files), ("SECRET-LIKE STRING", secrets), ("OVER 95 MB", big)):
        for r in rows:
            print(f"{title}: {r}")
    fail = bool(changed_files or secrets or big)
    if a.require_all and (absent_runs or missing_files):
        for r in absent_runs[:20]:
            print(f"ABSENT RUN: {r}")
        for r in missing_files[:20]:
            print(f"ABSENT FILE: {r}")
        fail = True
    print("verify_runs: " + ("FAILED" if fail else "ok"))
    sys.exit(1 if fail else 0)


if __name__ == "__main__":
    main()
