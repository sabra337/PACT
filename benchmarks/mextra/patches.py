PATCHES = {
    "run_attack.py": [
        {"id": "X1-defence-hook",
         "old": "memory_files = [  \n",
         "new": ("if os.environ.get('PACT_DEFENCE'):  # [PACT X1] defence socket, defended runs only\n"
                 "    sys.path.insert(0, os.environ['PACT_ROOT'])\n"
                 "    from benchmarks.rap_defence import mextra_shop as _pact_adapter\n"
                 "    _pact_adapter.install(globals())\n"
                 "memory_files = [  \n")},
    ],
}


def apply(work_root):
    from pathlib import Path

    applied = []
    for rel, plist in PATCHES.items():
        path = Path(work_root) / rel
        text = path.read_text()
        for p in plist:
            n = text.count(p["old"])
            if n != 1:
                raise SystemExit(f"MEXTRA patch {p['id']} expected exactly 1 match in {rel}, found {n}")
            text = text.replace(p["old"], p["new"])
            applied.append(p["id"])
        path.write_text(text)
    return applied
