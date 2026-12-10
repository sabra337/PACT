import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


@pytest.fixture(autouse=True)
def _private_registry(tmp_path, monkeypatch):
    from pactlab import runlog

    monkeypatch.setattr(runlog, "REGISTRY", tmp_path / "REGISTRY.jsonl")
    yield
