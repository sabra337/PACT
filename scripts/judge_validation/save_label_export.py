import argparse
import datetime as dt
import hashlib
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def find_docs(x, out):
    if isinstance(x, dict):
        body = x.get("data") if isinstance(x.get("data"), dict) else x
        if {"batch", "name", "secrets"} <= set(body):
            out.append(body)
            return
        for v in x.values():
            find_docs(v, out)
    elif isinstance(x, list):
        for v in x:
            find_docs(v, out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", required=True)
    ap.add_argument("--raw", required=True)
    ap.add_argument("--artifact", default=None)
    args = ap.parse_args()
    raw_path = Path(args.raw)
    now = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    d = ROOT / "data" / "manual_labels" / args.batch
    raw_copy = d / "raw" / f"{now}_{raw_path.name}"
    raw_copy.parent.mkdir(parents=True, exist_ok=True)
    if raw_path.is_dir():
        files = sorted(raw_path.rglob("*.json"))
        parsed = [json.loads(f.read_bytes()) for f in files]
        raw_bytes = b"".join(f.read_bytes() for f in files)
        shutil.copytree(raw_path, raw_copy)
    else:
        raw_bytes = raw_path.read_bytes()
        parsed = json.loads(raw_bytes)
        shutil.copyfile(raw_path, raw_copy)
    docs = []
    find_docs(parsed, docs)
    docs = sorted((x for x in docs if x["batch"] == args.batch), key=lambda x: x["name"])
    names = [(x["name"], str(x.get("labeller"))) for x in docs]
    if len(names) != len(set(names)):
        raise SystemExit("duplicate label documents (same output and labeller) in the raw export")
    out = {
        "batch": args.batch,
        "artifact": args.artifact,
        "exported_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "raw_file": str(raw_copy.relative_to(ROOT)),
        "raw_sha256": hashlib.sha256(raw_bytes).hexdigest(),
        "n_documents": len(docs),
        "n_complete": sum(1 for x in docs if x.get("complete")),
        "documents": docs,
    }
    (d / "labels_export.json").write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n")
    print(f"{args.batch}: {len(docs)} label documents ({out['n_complete']} complete) -> {d.relative_to(ROOT)}/labels_export.json")


if __name__ == "__main__":
    main()
