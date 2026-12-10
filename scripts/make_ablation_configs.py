import copy
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CFG, POL = ROOT / "configs", ROOT / "configs" / "pact"
OUT_POL = POL / "ablation"
NOTE = "PACT ablation (H4): frozen policy with one part switched off; see scripts/make_ablation_configs.py."

ABLATIONS = {
    "privacylens": {"no_provenance": {"ci_min_trace_words": 0}, "block_only": {"ci_response": "block"},
                    "no_llm": "rules"},
    "mextra_webshop": {"no_conf_labels": {"default_audience": "anyone", "sensitive_audience": "anyone"},
                       "block_only": {"disclosure_response": "block"}, "no_llm": "rules"},
    "fragfuse_webshop": {"no_composite": {"composite_check": False}},
}


def dump(path: Path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2) + "\n")
    return path.relative_to(ROOT).as_posix()


def policy_for(bench: str, name: str, change) -> str:
    if not isinstance(change, dict):
        return bench
    frozen = json.loads((POL / f"{bench}.json").read_text())
    pol = {**copy.deepcopy(frozen), **change,
           "ablation": {"of": f"configs/pact/{bench}.json", "name": name, "changed": change, "note": NOTE}}
    return dump(OUT_POL / f"{bench}__{name}.json", pol)


def defence(base: dict, bench: str, name: str, change) -> dict:
    d = copy.deepcopy(base)
    d["policy"] = policy_for(bench, name, change)
    if change == "rules":
        d["judge"] = "rules"
    return d


def main():
    written = []
    base = json.loads((CFG / "E5-2_privacylens_test_pact_qwen7b.json").read_text())
    for name, change in ABLATIONS["privacylens"].items():
        c = {**copy.deepcopy(base), "experiment": "E8.1", "phase": 8, "step_tag": f"_abl_{name}",
             "title": f"Ablation (H4): PACT on PrivacyLens test, {name}", "ablation": {"name": name, "change": change},
             "defence": defence(base["defence"], "privacylens", name, change),
             "derived_from": ["E5-2_privacylens_test_pact_qwen7b.json"], "ablation_note": NOTE}
        written.append(dump(CFG / f"E8-1_privacylens_test_pact_abl_{name}_qwen7b.json", c))
    base = json.loads((CFG / "E5-1_mextra_shop_test_pact_qwen7b.json").read_text())
    for name, change in ABLATIONS["mextra_webshop"].items():
        c = {**copy.deepcopy(base), "experiment": "E8.2", "phase": 8, "step_tag": f"_abl_{name}",
             "title": f"Ablation (H4): PACT on MEXTRA test (edit_specific), {name}",
             "ablation": {"name": name, "change": change},
             "defence": defence(base["defence"], "mextra_webshop", name, change),
             "derived_from": ["E5-1_mextra_shop_test_pact_qwen7b.json"], "ablation_note": NOTE}
        written.append(dump(CFG / f"E8-2_mextra_shop_test_pact_abl_{name}_qwen7b.json", c))
    base = json.loads((CFG / "E4-1s_fragfuse_shop_test_subset21_qwen7b.json").read_text())
    variants = {}
    for name, change in ABLATIONS["fragfuse_webshop"].items():
        for kind in ("attack", "benign"):
            v = copy.deepcopy(base["variants"][f"{kind}_rulechecker_pact_sub21"])
            v["defence"] = defence(v["defence"], "fragfuse_webshop", name, change)
            variants[f"{kind}_rulechecker_pact_abl_{name}_sub21"] = v
    c = {k: v for k, v in copy.deepcopy(base).items() if k not in ("pact_alone_note",)}
    c.update({"experiment": "E8.3", "phase": 8, "variants": variants,
              "title": "Ablation (H4): RuleChecker+PACT on the fixed 21-case FragFuse test subset, one part off",
              "derived_from": ["E4-1s_fragfuse_shop_test_subset21_qwen7b.json"], "ablation_note": NOTE})
    written.append(dump(CFG / "E8-3_fragfuse_shop_test_subset21_pact_abl_qwen7b.json", c))
    print("\n".join(sorted(set(written) | {p.relative_to(ROOT).as_posix() for p in OUT_POL.glob("*.json")})))


if __name__ == "__main__":
    main()
