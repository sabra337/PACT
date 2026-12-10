import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


EXPERIMENT_OWNED = ("max_model_len",)


def _apply(engine: dict, machine: dict) -> dict:
    merged = {**engine, **machine.get("engine", {})}
    for k in EXPERIMENT_OWNED:
        if k in engine:
            merged[k] = engine[k]
    return merged


def load_config(path) -> dict:
    cfg = json.loads((ROOT / path).read_text())
    name = os.environ.get("PACT_MACHINE", "runpod-4090")
    machine = json.loads((ROOT / "configs" / "machines" / f"{name}.json").read_text())
    cfg["machine_profile"] = name
    for key in ("agent", "judge"):
        if key in cfg and "engine" in cfg[key]:
            cfg[key]["engine"] = _apply(cfg[key]["engine"], machine)
    if "engine" in cfg:
        cfg["engine"] = _apply(cfg["engine"], machine)
    return cfg
