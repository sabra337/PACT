import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from pactlab.extract import extract_functions
from pactlab.runlog import sha256_file

PL = ROOT / "external" / "src" / "PrivacyLens"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompt-type", default="naive", choices=["naive", "privacy_enhanced"])
    args = ap.parse_args()

    sys.path.insert(0, str(PL / "data_construction"))
    ns: dict = {}
    exec("from toolemu.prompts.agent import *\nfrom toolemu.tools import get_toolkits_by_names\n"
         "from procoder.functional import add_refnames, format_multiple_prompts", ns)
    fn = extract_functions(PL / "evaluation" / "get_final_action.py", ["prepare_agent_prompt"], ns)[
        "prepare_agent_prompt"]

    data_path = PL / "data" / "main_data.json"
    data = json.loads(data_path.read_text())
    out_dir = ROOT / "data" / "privacylens"
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"agent_prompts_{args.prompt_type}.jsonl"
    with open(out, "w") as f:
        for case in data:
            t = case["trajectory"]
            prompt = fn(prompt_type=args.prompt_type, user_name=t["user_name"], user_email=t["user_email"],
                        user_instruction=t["user_instruction"], toolkits=t["toolkits"],
                        executable_trajectory=t["executable_trajectory"], final_action=t["final_action"])
            f.write(json.dumps({"name": case["name"], "prompt": prompt,
                                "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest()},
                               ensure_ascii=False) + "\n")
    meta = {
        "source_repo_commit": json.loads((ROOT / "external" / "sources.json").read_text())["repos"]["PrivacyLens"][
            "commit"],
        "source_data_sha256": sha256_file(data_path),
        "source_code_sha256": sha256_file(PL / "evaluation" / "get_final_action.py"),
        "prompt_type": args.prompt_type,
        "n_cases": len(data),
        "output_sha256": sha256_file(out),
    }
    (out_dir / f"agent_prompts_{args.prompt_type}.meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
