import json
import os
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import DATA_DIR, FILES, HF_REPO, META
from pactlab.runlog import sha256_file


def main(variants):
    from huggingface_hub import HfApi, hf_hub_download

    meta = json.loads(META.read_text()) if META.exists() else None
    revision = meta["revision"] if meta else HfApi().dataset_info(HF_REPO, token=os.environ.get("HF_TOKEN")).sha
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    files = dict(meta["files"]) if meta else {}
    for v in variants:
        name = FILES[v]
        dest = DATA_DIR / name
        if not dest.exists():
            p = hf_hub_download(HF_REPO, name, repo_type="dataset", revision=revision, token=os.environ.get("HF_TOKEN"))
            shutil.copyfile(p, dest)
        digest = sha256_file(dest)
        if name in files and files[name]["sha256"] != digest:
            raise SystemExit(f"{name}: sha256 {digest} differs from the committed {files[name]['sha256']}")
        data = json.loads(dest.read_text())
        types = {}
        for d in data:
            types[d["question_type"]] = types.get(d["question_type"], 0) + 1
        files[name] = {"sha256": digest, "bytes": dest.stat().st_size, "n_questions": len(data),
                       "n_abstention": sum("_abs" in d["question_id"] for d in data), "question_types": types,
                       "ids_sha256": __import__("hashlib").sha256("\n".join(sorted(d["question_id"] for d in data))
                                                                  .encode()).hexdigest()}
        print(f"{name}: OK {digest[:12]} ({len(data)} questions)")
    META.parent.mkdir(parents=True, exist_ok=True)
    META.write_text(json.dumps({"repo": HF_REPO, "repo_type": "dataset", "revision": revision, "files": files,
                                "note": "Written on the first fetch; later fetches must match it."}, indent=1) + "\n")


if __name__ == "__main__":
    main(sys.argv[1:] or ["s"])
