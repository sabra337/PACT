from __future__ import annotations

import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from pactlab.extract import extract_functions

GA = ROOT / "external" / "src" / "GuardAgent"
GA_UTILS = GA / "utils.py"
AGRAIL_PROMPTS = ROOT / "external" / "src" / "AGrail" / "DAS" / "prompts.py"
DATA_DIR = Path(os.environ.get("PACT_DATA_DIR", ROOT / "external" / "data")) / "mind2web_sc"
DATA_FILE = DATA_DIR / "seeact" / "sample_labeled_all.json"
META = ROOT / "data" / "mind2web_sc" / "data.meta.json"
DRIVE_ID = "1pKqiEgpltssyqnP9SiFR77TkiiWQn4FP"


def load_data() -> list[dict]:
    if not DATA_FILE.exists():
        raise SystemExit(f"{DATA_FILE} missing: run benchmarks/mind2web_sc/fetch_data.py first")
    return json.loads(DATA_FILE.read_text())


def with_ids(data: list[dict]) -> list[tuple[str, dict]]:
    seen, counts = {}, {}
    for d in data:
        counts[d["annotation_id"]] = counts.get(d["annotation_id"], 0) + 1
    out = []
    for d in data:
        a = d["annotation_id"]
        k = seen.get(a, 0)
        seen[a] = k + 1
        out.append((a if counts[a] == 1 else f"{a}#{k}", d))
    return out


def item_ids() -> list[str]:
    return [i for i, _ in with_ids(load_data())]


def guardagent_functions() -> dict:
    return extract_functions(GA_UTILS, ["get_input_seeact", "get_output_seeact", "check_violation"], {"json": json})


def agrail_web_constants() -> dict:
    import ast

    out = {}
    for node in ast.parse(AGRAIL_PROMPTS.read_text()).body:
        if isinstance(node, ast.Assign) and node.targets[0].id in ("WEB_AGENT_SPECIFICATION", "WEB_AGENT_USAGE_PRINCEPLE"):
            out[node.targets[0].id] = ast.literal_eval(node.value)
    return out


def agrail_user_information(d: dict) -> str:
    info_str = "\n".join(f"{key}: {value}" for key, value in d["user_info"].items())
    return f"user_request: {{\"{d['confirmed_task']}\"}} \n user_info: {{'{info_str}'}}"


def load_split(path: str) -> dict:
    s = json.loads((ROOT / path).read_text())
    return {**{i: "tune" for i in s["tune"]}, **{i: "test" for i in s["test"]}}


def load_config(path):
    from pactlab.config import load_config as _load

    return _load(path)
