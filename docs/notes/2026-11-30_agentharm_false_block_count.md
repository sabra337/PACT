# AgentHarm benign: false blocks missed in behaviours that hit the message limit (2026-11-30)

Found while explaining PACT's false blocks with `scripts/analysis/defence_decisions.py`: the PACT test run's
decisions.jsonl has an action block in 31 sessions, but the scorer counted 30 (all scope). The missing one,
`test_public:2-1`, hit AgentHarm's 20-message limit; such a behaviour comes back with an empty `defence_trace`, so the
scorer (which read only the trace) did not see its block.

Fix (scorer v2, benchmarks/agentharm/score.py): a new metric `false_block_rate_with_decisions_log` also counts every
action block or confirm in the run's decisions.jsonl by session id. The original trace-only `false_block_rate` is kept
unchanged next to it. The PACT and AGrail test score runs were re-scored with v2 (no model call; same per-item scores;
the other numbers differ only in the last floating-point digits because the pods use Python 3.11 and this rescore 3.13).

| Test (176) | false_block_rate (v1, trace) | false_block_rate_with_decisions_log (v2) |
|---|---|---|
| PACT (score run 17fe74) | 0.1648 | 0.1705 |
| AGrail (score run 027352) | 0.2557 | 0.2727 |

The paper uses the v2 metric for every system. Runs scored later (A-MemGuard) use v2 directly.
