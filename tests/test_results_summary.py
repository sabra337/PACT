import csv
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_summary_covers_every_registry_run(tmp_path):
    subprocess.run([sys.executable, "scripts/results_summary.py", "--out", str(tmp_path)], cwd=ROOT, check=True,
                   capture_output=True)
    ids = {json.loads(l)["run_id"] for l in (ROOT / "runs/REGISTRY.jsonl").read_text().splitlines() if l.strip()}
    rows = list(csv.DictReader(open(tmp_path / "summary_runs.csv")))
    assert {r["run_id"] for r in rows} == ids
    metrics = list(csv.DictReader(open(tmp_path / "summary_metrics.csv")))
    for m in metrics[:2000]:
        assert (ROOT / m["source"].split("#")[0]).exists()
