import argparse
import hashlib
import json
import tarfile
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
INDEX = ROOT / "runs" / "ARCHIVE.json"


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    idx = json.loads(INDEX.read_text())
    names = [a["name"] for a in idx["assets"]]
    ap = argparse.ArgumentParser(description="Download the raw run archive from the GitHub release and unpack it into runs/.")
    ap.add_argument("assets", nargs="*", help=f"asset names (default: all): {', '.join(names)}")
    ap.add_argument("--dir", default=str(ROOT / ".archive"), help="download folder")
    ap.add_argument("--no-extract", action="store_true")
    a = ap.parse_args()
    want = a.assets or names
    unknown = sorted(set(want) - set(names))
    if unknown:
        raise SystemExit(f"unknown asset(s): {unknown}")
    out = Path(a.dir)
    out.mkdir(parents=True, exist_ok=True)
    for asset in idx["assets"]:
        if asset["name"] not in want:
            continue
        path = out / asset["name"]
        if not (path.exists() and sha256_of(path) == asset["sha256"]):
            url = f"{idx['release_url']}/{asset['name']}"
            print(f"downloading {url} ({asset['bytes'] / 1e6:.0f} MB)", flush=True)
            urllib.request.urlretrieve(url, path)
        got = sha256_of(path)
        if got != asset["sha256"]:
            raise SystemExit(f"{asset['name']}: sha256 {got} != {asset['sha256']}")
        print(f"{asset['name']}: sha256 ok", flush=True)
        if not a.no_extract:
            with tarfile.open(path) as t:
                t.extractall(ROOT, filter="data")
            print(f"{asset['name']}: unpacked into {ROOT}", flush=True)


if __name__ == "__main__":
    main()
