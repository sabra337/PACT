import ast
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MAP = ROOT / "freeze" / "code_equivalence.json"


def normalised(src: str) -> str:
    t = ast.parse(src)
    for n in ast.walk(t):
        if isinstance(n, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)) and n.body \
                and isinstance(n.body[0], ast.Expr) and isinstance(n.body[0].value, ast.Constant) \
                and isinstance(n.body[0].value.value, str):
            n.body = n.body[1:] or [ast.Pass()]
    return hashlib.sha256(ast.unparse(t).encode()).hexdigest()


def main():
    m = json.loads(MAP.read_text())
    here = f"{sys.version_info.major}.{sys.version_info.minor}"
    if here != m["python"]:
        print(f"note: hashes were computed with Python {m['python']}; this is {here} (ast.unparse can differ)")
    files = m["files"]
    bad, missing = [], []
    for rel, e in sorted(files.items()):
        p = ROOT / rel
        if not p.exists():
            missing.append(rel)
        elif normalised(p.read_text()) != e["normalised_sha256"]:
            bad.append(rel)
    extra = sorted(p.relative_to(ROOT).as_posix() for p in ROOT.glob("[!.]*/**/*.py")
                   if "external" not in p.parts and p.relative_to(ROOT).as_posix() not in files)
    same = sum(1 for e in files.values() if e.get("original") and not e.get("note"))
    changed = {k: e["note"] for k, e in files.items() if e.get("original") and e.get("note")}
    print(f"{len(files)} Python files; {same} are the experiment code with comments and docstrings removed "
          f"(same syntax tree); {len(changed)} have a recorded change:")
    for k, v in sorted(changed.items()):
        print(f"  {k}: {v}")
    reported = {}
    for mf in ROOT.glob("runs/*/*/manifest.json"):
        for path, digest in (json.loads(mf.read_text()).get("inputs") or {}).items():
            if path in files or any(e.get("original") == path for e in files.values()):
                reported.setdefault(path, set()).add(digest)
    final = {e["original"]: e["original_sha256"] for e in files.values() if e.get("original")}
    n_rec = sum(len(v) for v in reported.values())
    n_final = sum(1 for p, v in reported.items() for d in v if final.get(p) == d)
    print(f"code-file hashes recorded in the run manifests present here: {n_rec} distinct; "
          f"{n_final} are the final version of the file")
    for title, rows in (("DIFFERS FROM RECORD", bad), ("MISSING", missing), ("NOT IN RECORD", extra)):
        for r in rows:
            print(f"{title}: {r}")
    print("verify_code: " + ("FAILED" if bad or missing else "ok"))
    sys.exit(1 if bad or missing else 0)


if __name__ == "__main__":
    main()
