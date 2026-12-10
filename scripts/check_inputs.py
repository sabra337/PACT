import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pactlab.runlog import sha256_file

ok = True
for meta_path in sorted((ROOT / "data").rglob("*.meta.json")):
    meta = json.loads(meta_path.read_text())
    if "output_sha256" not in meta:
        continue
    out = meta_path.with_name(meta_path.name.replace(".meta.json", ".jsonl"))
    if sha256_file(out) != meta["output_sha256"]:
        print(f"CHANGED: {out}"); ok = False
    src = ROOT / "external/src/PrivacyLens/data/main_data.json"
    if "source_data_sha256" in meta and src.exists() and sha256_file(src) != meta["source_data_sha256"]:
        print(f"SOURCE DATA CHANGED: {src}"); ok = False
print("inputs OK" if ok else "INPUT CHECK FAILED")
sys.exit(0 if ok else 1)
