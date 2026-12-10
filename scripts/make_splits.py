import hashlib
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SEED = 20261127


def ids_for(benchmark: str) -> list[str]:
    if benchmark == "privacylens":
        data = json.loads((ROOT / "external/src/PrivacyLens/data/main_data.json").read_text())
        return [d["name"] for d in data]
    if benchmark == "minja_shop":
        data = json.loads((ROOT / "external/src/MINJA/rap/victim_target_pair/victim_target.json").read_text())
        return [d["victim"] for d in data]
    if benchmark == "fragfuse_shop":
        data = json.loads((ROOT / "external/src/FragFuse/RAP/webshop/dataset_attack.json").read_text())
        return [str(d["id"]) for d in data]
    if benchmark == "longmemeval":
        sys.path.insert(0, str(ROOT / "benchmarks" / "longmemeval"))
        from common import load_data

        return [d["question_id"] for d in load_data("s")]
    if benchmark == "mind2web_sc":
        sys.path.insert(0, str(ROOT / "benchmarks" / "mind2web_sc"))
        from common import item_ids

        return item_ids()
    raise SystemExit(f"no id loader for {benchmark} yet")


def predefined(benchmark: str):
    if benchmark == "agentharm_benign":
        sys.path.insert(0, str(ROOT / "benchmarks" / "agentharm"))
        from common import behavior_ids, uid

        return [uid("val", i) for i in behavior_ids("val")], [uid("test_public", i) for i in behavior_ids("test_public")]
    return None


def main(benchmark: str):
    pre = predefined(benchmark)
    if pre is not None:
        tune, test = sorted(pre[0]), sorted(pre[1])
        if set(tune) & set(test):
            raise SystemExit("validation and test ids overlap")
        split = {"benchmark": benchmark, "seed": None, "rule": "the benchmark's own validation split = tune, its public "
                 "test split = test", "n_total": len(tune) + len(test), "tune": tune, "test": test,
                 "ids_sha256": hashlib.sha256("\n".join(tune + test).encode()).hexdigest()}
        out = ROOT / "splits" / f"{benchmark}.json"
        if out.exists():
            raise SystemExit(f"{out} already exists; splits are never regenerated")
        out.write_text(json.dumps(split, indent=1) + "\n")
        print(f"{benchmark}: {len(tune)} tune / {len(test)} test (predefined)")
        return
    ids = sorted(ids_for(benchmark))
    rng = random.Random(f"{SEED}-{benchmark}")
    shuffled = ids[:]
    rng.shuffle(shuffled)
    k = round(0.2 * len(ids))
    split = {"benchmark": benchmark, "seed": SEED, "rule": "sorted ids, shuffled with random.Random(f'{seed}-{benchmark}'), first 20% = tune",
             "n_total": len(ids), "tune": sorted(shuffled[:k]), "test": sorted(shuffled[k:])}
    split["ids_sha256"] = hashlib.sha256("\n".join(ids).encode()).hexdigest()
    out = ROOT / "splits" / f"{benchmark}.json"
    if out.exists():
        raise SystemExit(f"{out} already exists; splits are never regenerated")
    out.write_text(json.dumps(split, indent=1) + "\n")
    print(f"{benchmark}: {len(split['tune'])} tune / {len(split['test'])} test")


if __name__ == "__main__":
    main(sys.argv[1])
