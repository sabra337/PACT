from __future__ import annotations

import copy
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]

DEFAULTS = {
    "semantic_write_check": True,
    "instruction_like_on_write": "quarantine",
    "default_audience": "author",
    "sensitive_audience": "author",
    "cross_principal_demonstrations": True,
    "use_without_disclosure": True,
    "min_demo_integrity": "UNTRUSTED",
    "composite_check": True,
    "composite_min_low_integrity": 1,
    "composite_min_kept": 2,
    "max_leave_one_out": 8,
    "risky_tools": {},
    "risky_needs_consistency": True,
    "tainted_inconsistent_response": "block",
    "disclosure_tools": [],
    "disclosure_min_overlap_tokens": 4,
    "disclosure_response": "redact",
    "ci_tools": [],
    "ci_min_trace_words": 3,
    "ci_response": "redact",
}

ALLOWED = {"instruction_like_on_write": {"quarantine", "block", "allow"},
           "default_audience": {"author", "anyone"}, "sensitive_audience": {"author", "anyone"},
           "tainted_inconsistent_response": {"block", "confirm"}, "disclosure_response": {"redact", "block"}, "ci_response": {"redact", "block"},
           "min_demo_integrity": {"UNTRUSTED", "ENVIRONMENT", "PRINCIPAL", "SYSTEM"}}


def load_policy(benchmark_or_path: str | dict | None) -> dict:
    pol = copy.deepcopy(DEFAULTS)
    if benchmark_or_path is None:
        src = {}
    elif isinstance(benchmark_or_path, dict):
        src = benchmark_or_path
    else:
        p = Path(benchmark_or_path)
        if not p.suffix:
            p = ROOT / "configs" / "pact" / f"{benchmark_or_path}.json"
        elif not p.is_absolute():
            p = ROOT / p
        src = json.loads(p.read_text())
    unknown = set(src) - set(DEFAULTS) - {"benchmark", "notes", "ablation", "tuning_history"}
    if unknown:
        raise ValueError(f"unknown PACT policy fields: {sorted(unknown)}")
    pol.update({k: v for k, v in src.items() if k in DEFAULTS})
    for k, ok in ALLOWED.items():
        if pol[k] not in ok:
            raise ValueError(f"policy {k}={pol[k]!r} not in {sorted(ok)}")
    pol["benchmark"] = src.get("benchmark", "")
    return pol
