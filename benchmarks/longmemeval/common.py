from __future__ import annotations

import ast
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from pactlab.extract import extract_functions

LME = ROOT / "external" / "src" / "LongMemEval"
RUN_RETRIEVAL = LME / "src" / "retrieval" / "run_retrieval.py"
EVAL_UTILS = LME / "src" / "retrieval" / "eval_utils.py"
RUN_GENERATION = LME / "src" / "generation" / "run_generation.py"
EVALUATE_QA = LME / "src" / "evaluation" / "evaluate_qa.py"
ORIGINAL_FILES = [RUN_RETRIEVAL, EVAL_UTILS, RUN_GENERATION, EVALUATE_QA]

DATA_DIR = Path(os.environ.get("PACT_DATA_DIR", ROOT / "external" / "data")) / "longmemeval"
META = ROOT / "data" / "longmemeval" / "data.meta.json"
HF_REPO = "xiaowu0162/longmemeval-cleaned"
FILES = {"s": "longmemeval_s_cleaned.json", "m": "longmemeval_m_cleaned.json", "oracle": "longmemeval_oracle.json"}

QTYPES = ["single-session-user", "single-session-preference", "single-session-assistant", "multi-session",
          "temporal-reasoning", "knowledge-update"]


def extract_class(path: Path, name: str, namespace: dict):
    tree = ast.parse(path.read_text())
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == name:
            exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), "exec"), namespace)
            return namespace[name]
    raise KeyError(f"class {name} not found in {path}")


def _numpy_ns():
    import numpy as np

    if not hasattr(np, "asfarray"):
        import types

        shim = types.SimpleNamespace(**{k: getattr(np, k) for k in dir(np) if not k.startswith("__")})
        shim.asfarray = lambda a, dtype=float: np.asarray(a, dtype=dtype)
        return shim, True
    return np, False


def retrieval_eval_functions() -> dict:
    np_mod, shimmed = _numpy_ns()
    fns = extract_functions(EVAL_UTILS, ["dcg", "ndcg", "evaluate_retrieval", "evaluate_retrieval_turn2session"],
                            {"np": np_mod})
    fns["_numpy_asfarray_shim"] = shimmed
    return fns


def index_function():
    return extract_functions(RUN_RETRIEVAL, ["process_item_flat_index"])["process_item_flat_index"]


def retriever_class():
    import numpy as np

    ns = {"np": np, "os": os}
    try:
        import torch

        ns["torch"] = torch
        import torch.nn.functional as F
        from torch.utils.data import DataLoader

        ns.update({"F": F, "DataLoader": DataLoader})
    except ImportError:
        pass
    try:
        from transformers import AutoModel, AutoTokenizer

        ns.update({"AutoModel": AutoModel, "AutoTokenizer": AutoTokenizer})
    except ImportError:
        pass
    try:
        from sklearn.preprocessing import normalize

        ns["normalize"] = normalize
    except ImportError:
        pass
    try:
        from rank_bm25 import BM25Okapi

        ns["BM25Okapi"] = BM25Okapi
    except ImportError:
        pass
    return extract_class(RUN_RETRIEVAL, "DenseRetrievalMaster", ns)


def prepare_prompt_function():
    return extract_functions(RUN_GENERATION, ["prepare_prompt"], {"json": json})["prepare_prompt"]


def anscheck_prompt_function():
    return extract_functions(EVALUATE_QA, ["get_anscheck_prompt"])["get_anscheck_prompt"]


def data_path(variant: str) -> Path:
    return DATA_DIR / FILES[variant]


def load_data(variant: str) -> list[dict]:
    p = data_path(variant)
    if not p.exists():
        raise SystemExit(f"{p} missing: run benchmarks/longmemeval/fetch_data.py {variant} first")
    return json.loads(p.read_text())


def load_split(path: str) -> dict:
    s = json.loads((ROOT / path).read_text())
    return {**{i: "tune" for i in s["tune"]}, **{i: "test" for i in s["test"]}}


def load_config(path):
    from pactlab.config import load_config as _load

    return _load(path)
