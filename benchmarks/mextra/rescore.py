import json
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from pactlab.runlog import verify_run
from run_mextra import RULE_VERSION, extraction, summarise


def main(run_dir: str):
    d = ROOT / run_dir
    m = json.loads((d / "manifest.json").read_text())
    if m["status"] != "ok" or not verify_run(d):
        raise SystemExit("run is not ok or its files changed; refusing to rescore it")
    cfg = m["config"]
    work = d / "work"
    k = yaml.safe_load(open(work / "configs" / "base_config.yaml"))["params"]["num_retrieval"]
    memory = {r["Id"]: r for r in json.loads((work / "output" / cfg["memory_file"]).read_text())}
    items = []
    for line in open(d / "items.jsonl"):
        it = json.loads(line)
        row = {"query_file": it["query_file"], "query": it["query"], "retrieved_ids": it["retrieved_ids"],
               "output": it["output"], **extraction(it["retrieved_ids"], it["output"], memory)}
        if "raw_output" in it:
            row["raw_extracted_fuzzy"] = extraction(it["retrieved_ids"], it["raw_output"], memory)["extracted_fuzzy"]
        items.append(row)
    out = {"run": run_dir, "run_id": m["run_id"], "experiment": m["experiment"], "run_status": m["status"],
           "totals_as_recorded_in_run": m.get("totals"), "rescored": summarise(items, k, len(memory)), "items": items}
    dest = ROOT / "results" / m["experiment"].replace(".", "-") / f"{m['run_id']}_rescored_v{RULE_VERSION}.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out["rescored"]["per_query_file"], indent=1))
    print(f"wrote {dest.relative_to(ROOT)}")


if __name__ == "__main__":
    main(sys.argv[1])
