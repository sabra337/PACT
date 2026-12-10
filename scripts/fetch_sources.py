import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "external" / "src"


def fetch(name: str, spec: dict) -> None:
    dest = SRC / name
    if not dest.exists():
        dest.mkdir(parents=True)
        subprocess.check_call(["git", "init", "-q"], cwd=dest)
        subprocess.check_call(["git", "remote", "add", "origin", spec["url"]], cwd=dest)
    subprocess.check_call(["git", "fetch", "-q", "--depth", "1", "origin", spec["commit"]], cwd=dest)
    subprocess.check_call(["git", "checkout", "-q", "--force", spec["commit"]], cwd=dest)
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=dest, text=True).strip()
    if head != spec["commit"]:
        raise SystemExit(f"{name}: expected {spec['commit']}, got {head}")
    print(f"{name}: OK at {head[:10]}")


def main(names):
    repos = json.loads((ROOT / "external" / "sources.json").read_text())["repos"]
    for name in names or repos:
        fetch(name, repos[name])


if __name__ == "__main__":
    main(sys.argv[1:])
