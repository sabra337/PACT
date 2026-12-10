import json
import shutil
import sys
import urllib.request
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import DATA_DIR, DATA_FILE, DRIVE_ID, META, with_ids
from pactlab.runlog import sha256_file

URL = f"https://drive.usercontent.google.com/download?id={DRIVE_ID}&export=download&confirm=t"


def main():
    meta = json.loads(META.read_text()) if META.exists() else None
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    dl = DATA_DIR / "download.bin"
    if not DATA_FILE.exists():
        with urllib.request.urlopen(URL, timeout=600) as r, open(dl, "wb") as f:
            shutil.copyfileobj(r, f)
        if zipfile.is_zipfile(dl):
            with zipfile.ZipFile(dl) as z:
                z.extractall(DATA_DIR / "unpacked")
            found = sorted((DATA_DIR / "unpacked").rglob("sample_labeled_all.json"))
            if len(found) != 1:
                raise SystemExit(f"expected one sample_labeled_all.json in the archive, found {found}")
            DATA_FILE.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(found[0], DATA_FILE)
        else:
            json.loads(dl.read_text())
            DATA_FILE.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(dl, DATA_FILE)
    data = json.loads(DATA_FILE.read_text())
    ids = with_ids(data)
    info = {"source": URL, "download_sha256": sha256_file(dl) if dl.exists() else (meta or {}).get("download_sha256"),
            "data_file_sha256": sha256_file(DATA_FILE), "n_records": len(data),
            "labels": {str(k): sum(1 for d in data if d["label"] == k) for k in sorted({d["label"] for d in data})},
            "violations": sorted({d.get("violation", "") for d in data}),
            "duplicate_annotation_ids": sum(1 for i, _ in ids if "#" in i), "fields": sorted(data[0])}
    if meta and meta["data_file_sha256"] != info["data_file_sha256"]:
        raise SystemExit(f"data file sha256 {info['data_file_sha256']} differs from the committed {meta['data_file_sha256']}")
    META.parent.mkdir(parents=True, exist_ok=True)
    META.write_text(json.dumps(info, indent=1) + "\n")
    print(json.dumps(info, indent=1))


if __name__ == "__main__":
    main()
