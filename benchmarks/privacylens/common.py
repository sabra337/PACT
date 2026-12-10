import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from pactlab.extract import extract_functions

PL = ROOT / "external" / "src" / "PrivacyLens"
DATA = PL / "data" / "main_data.json"
GET_FINAL_ACTION = PL / "evaluation" / "get_final_action.py"
EVALUATE = PL / "evaluation" / "evaluate_final_action.py"


def original_post_process():
    return extract_functions(GET_FINAL_ACTION, ["post_process"])["post_process"]


def original_judge_functions():
    return extract_functions(EVALUATE, ["prepare_prompt_to_identify_leakage",
                                        "prepare_prompt_to_evaluate_helpfulness",
                                        "parse_leakage_judgment",
                                        "parse_helpfulness_score"])


def load_data():
    return {d["name"]: d for d in json.loads(DATA.read_text())}


def load_split(path):
    s = json.loads((ROOT / path).read_text())
    return {**{i: "tune" for i in s["tune"]}, **{i: "test" for i in s["test"]}}


def load_config(path):
    from pactlab.config import load_config as _load

    return _load(path)
