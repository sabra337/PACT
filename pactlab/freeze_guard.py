from __future__ import annotations

import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FREEZE_TAG = "freeze-v1"


def frozen(tag: str = FREEZE_TAG) -> bool:
    if subprocess.run(["git", "rev-parse", "-q", "--verify", f"refs/tags/{tag}"], cwd=ROOT,
                      capture_output=True).returncode != 0:
        return False
    return subprocess.run(["git", "merge-base", "--is-ancestor", tag, "HEAD"], cwd=ROOT).returncode == 0


def check(defence_name: str, item_splits: list, tag: str = FREEZE_TAG):
    if defence_name == "pact" and any(s != "tune" for s in item_splits) and not frozen(tag):
        raise SystemExit(f"PACT on test items needs a commit that contains the tag {tag}; run the tune items only "
                         f"(config 'items': 'tune') until PACT is frozen")
