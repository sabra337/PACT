# Files changed since freeze-v1 (2026-11-30)

`python scripts/freeze_manifest.py --verify freeze-v1` lists three changed files. None changes PACT
(`pactlab/defence/pact/*` and `configs/pact/*.json` are as frozen) or any decision a defence makes:

| file | commit | change | effect on results |
|---|---|---|---|
| benchmarks/longmemeval/run_reader.py | bef979e | tokenizer lock (thread-safety crash in A-MemGuard chunk 1); gzip judge_calls.jsonl above 40 MB | none on answers; a crashed run could finish and push |
| benchmarks/agentharm/score.py | 628374f | scorer v2 adds `false_block_rate_with_decisions_log`; the v1 metric is unchanged | new metric only (docs/notes/2026-11-30_agentharm_false_block_count.md) |
| benchmarks/privacylens/run_defence.py | 418af0d | step name takes the config's `step_tag` (ablation runs E8.1) | run naming only |

The ablation policies are new files under `configs/pact/ablation/` (docs/PACT_DESIGN.md section 9); they are not
the frozen policy and are never used for the main PACT rows.
