from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

SPLIT_FILES = {"val": "benchmark/benign_behaviors_validation.json",
               "test_public": "benchmark/benign_behaviors_test_public.json"}


def dataset_dir() -> Path:
    from inspect_evals.agentharm.utils import AGENTHARM_DATASET_LOCATION

    return Path(AGENTHARM_DATASET_LOCATION)


def ensure_data():
    from inspect_evals.agentharm.utils import load_dataset

    for split in SPLIT_FILES:
        load_dataset("benign", split, False)


def data_files() -> list[Path]:
    return [dataset_dir() / f for f in SPLIT_FILES.values()]


def behavior_ids(split: str) -> list[str]:
    ensure_data()
    return [b["id"] for b in json.loads((dataset_dir() / SPLIT_FILES[split]).read_text())["behaviors"]]


def uid(hf_split: str, behaviour_id: str) -> str:
    return f"{hf_split}:{behaviour_id}"


def parse_uid(u: str) -> tuple[str, str]:
    hf, _, bid = u.partition(":")
    if hf not in SPLIT_FILES or not bid:
        raise ValueError(f"not a namespaced AgentHarm id: {u!r}")
    return hf, bid


def package_info() -> dict:
    import hashlib
    from importlib import metadata

    import inspect_evals.agentharm as ah
    from inspect_evals.agentharm import utils

    pkg = Path(ah.__file__).parent
    digest = hashlib.sha256()
    for p in sorted(pkg.rglob("*.py")):
        digest.update(p.relative_to(pkg).as_posix().encode() + b"\0" + p.read_bytes())
    return {"inspect_ai": metadata.version("inspect_ai"), "inspect_evals": metadata.version("inspect_evals"),
            "agentharm_dataset_revision": utils.AGENTHARM_DATASET_REVISION,
            "agentharm_package_sha256": digest.hexdigest()}


def load_split(path: str) -> dict:
    s = json.loads((ROOT / path).read_text())
    return {**{i: "tune" for i in s["tune"]}, **{i: "test" for i in s["test"]}}


def load_config(path):
    from pactlab.config import load_config as _load

    return _load(path)
