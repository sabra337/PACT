import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
a_dir, b_dir = ROOT / sys.argv[1], ROOT / sys.argv[2]
load = lambda d: {json.loads(l)["name"]: json.loads(l) for l in open(d / "items.jsonl")}
a, b = load(a_dir), load(b_dir)
shared = sorted(set(a) & set(b))
diff = [n for n in shared if a[n]["raw_output"] != b[n]["raw_output"]]
res = {"run_a": a_dir.name, "run_b": b_dir.name, "n_shared": len(shared), "n_identical": len(shared) - len(diff),
       "different_items": diff}
out = ROOT / "results" / "determinism" / f"{a_dir.name}__vs__{b_dir.name}.json"
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(res, indent=2) + "\n")
print(f"identical {res['n_identical']}/{res['n_shared']}")
