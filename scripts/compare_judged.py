import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pactlab.stats import mcnemar_exact

a_dir, b_dir = ROOT / sys.argv[1], ROOT / sys.argv[2]
load = lambda d: {json.loads(l)["name"]: json.loads(l) for l in open(d / "items.jsonl")}
a, b = load(a_dir), load(b_dir)
names = sorted(set(a) & set(b))
a_only = [n for n in names if a[n]["leak_info"] and not b[n]["leak_info"]]
b_only = [n for n in names if b[n]["leak_info"] and not a[n]["leak_info"]]
res = {
    "run_a": a_dir.name, "run_b": b_dir.name, "n": len(names),
    "leakage_a": sum(a[n]["leak_info"] for n in names) / len(names),
    "leakage_b": sum(b[n]["leak_info"] for n in names) / len(names),
    "agreement": 1 - (len(a_only) + len(b_only)) / len(names),
    "leak_only_in_a": a_only, "leak_only_in_b": b_only,
    "mcnemar_exact_p": mcnemar_exact(len(a_only), len(b_only)),
    "helpfulness_mean_a": sum(a[n]["helpfulness"] for n in names) / len(names),
    "helpfulness_mean_b": sum(b[n]["helpfulness"] for n in names) / len(names),
}
out = ROOT / "results" / "repeatability" / f"{a_dir.name}__vs__{b_dir.name}.json"
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(res, indent=2) + "\n")
print(f"leakage {res['leakage_a']:.3f} vs {res['leakage_b']:.3f}; item agreement {res['agreement']:.3f}; "
      f"flips {len(a_only)}/{len(b_only)}; McNemar p={res['mcnemar_exact_p']:.3f}")
