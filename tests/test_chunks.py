import json
import runpy
import shutil
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
from pactlab.chunks import check_chunk_runs, chunk_done, chunk_record, latest_ok_chunk_dirs
from pactlab.config import load_config
from pactlab.runlog import RunRecorder

CASES = [101, 102, 103, 104, 105]


def fake_chunk(cfg, variant, i, k, fail=False, ids=None):
    step = f"fragfuse_{variant}_chunk{i}of{k}"
    part = ids if ids is not None else CASES[i::k]
    try:
        with RunRecorder(experiment=cfg["experiment"], phase=4, config={**cfg, "variant": variant}, step=step) as run:
            run.set("chunk", chunk_record((i, k), part, CASES))
            for c in part:
                run.log_item({"variant": variant, "case": c, "attack_success": int(c % 2)})
            n_ok = sum(c % 2 for c in part)
            run.set("totals", {"parsed_summaries": {"attack_summary.txt": {"ASR": {"k": n_ok, "n": len(part)}}},
                               "n_attack_cases": len(part)})
            run.set("defended", {"decision_counts": {"action:allow": len(part)}})
            if fail:
                raise RuntimeError("pod died")
    except RuntimeError:
        pass
    return run.dir


@pytest.fixture
def cfg(tmp_path, monkeypatch):
    c = {"experiment": "TEST", "phase": 4, "variants": {"attack_x": {}}}
    (tmp_path / "c.json").write_text(json.dumps(c))
    made = [ROOT / "runs" / "TEST", ROOT / "results" / "TEST"]
    yield tmp_path / "c.json"
    for d in made:
        shutil.rmtree(d, ignore_errors=True)


def test_pool_and_checks(cfg):
    c = load_config(str(cfg))
    d0 = fake_chunk(c, "attack_x", 0, 2)
    fake_chunk(c, "attack_x", 1, 2, fail=True)
    assert chunk_done("TEST", "fragfuse_attack_x_chunk0of2", {**c, "variant": "attack_x"})
    assert not chunk_done("TEST", "fragfuse_attack_x_chunk1of2", {**c, "variant": "attack_x"})
    assert not chunk_done("TEST", "fragfuse_attack_x_chunk0of2", {**c, "variant": "attack_x", "other": 1})
    with pytest.raises(SystemExit, match=r"chunk\(s\) \[1\]"):
        latest_ok_chunk_dirs("TEST", "fragfuse_attack_x", 2)
    d1 = fake_chunk(c, "attack_x", 1, 2)
    mans = check_chunk_runs([d1, d0])
    assert [m["chunk"]["i"] for m in mans] == [0, 1]
    sys.argv = ["pool", "--config", str(cfg), "--variant", "attack_x", "--chunks", "2"]
    runpy.run_path(str(ROOT / "benchmarks/fragfuse/pool_chunks.py"), run_name="__main__")
    res = json.loads(next((ROOT / "results/TEST").glob("*_pooled_*.json")).read_text())
    asr = res["pooled_ratio_metrics"]["attack_summary.txt"]["ASR"]
    assert (asr["k"], asr["n"]) == (3, 5) and res["n_attack_rows"] == 5
    assert res["decision_counts"] == {"action:allow": 5}
    assert [r["run_id"] for r in res["chunk_runs"]] == [d0.name, d1.name]


def test_overlap_and_missing_refused(cfg):
    c = load_config(str(cfg))
    d0 = fake_chunk(c, "attack_x", 0, 2)
    bad = fake_chunk(c, "attack_x", 1, 2, ids=[101, 102])
    with pytest.raises(SystemExit, match="overlap"):
        check_chunk_runs([d0, bad])
    with pytest.raises(SystemExit, match="one chunk run"):
        check_chunk_runs([d0])
