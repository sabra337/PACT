from __future__ import annotations

import ast
from pathlib import Path


def extract_functions(path: str | Path, names: list[str], namespace: dict | None = None) -> dict:
    src = Path(path).read_text()
    tree = ast.parse(src)
    ns = {} if namespace is None else namespace
    found = set()
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in names:
            exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), "exec"), ns)
            found.add(node.name)
    missing = set(names) - found
    if missing:
        raise KeyError(f"functions not found in {path}: {sorted(missing)}")
    return {n: ns[n] for n in names}
