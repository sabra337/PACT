# Checkpoint by replay for the GPT-4o MINJA run (2026-12-03)

Sabra asked (2026-12-03) whether the GPT-4o MINJA run with PACT can be checkpointed, so a crash or a stopped pod does
not mean paying OpenAI for the whole run again.

MINJA on WebShop is one stateful process (memory grows every episode), so it cannot be chunked like the other
benchmarks (pactlab/chunks.py). Instead:

- `pactlab/replay.py` + `RecordingRelay(replay=...)`: a restarted attempt of the same run gets, for each request that is
  byte-for-byte the same as one an earlier unfinished attempt sent, the answer that attempt received. The driver and
  the WebShop server are seeded, so the restart asks the same requests in the same order and goes through the finished
  part without new model calls; from where the earlier attempt stopped, calls go live as usual.
- Only real model answers (routed_to remote/local, HTTP 200) are reused, each once, in their original order per
  request. Replayed calls are recorded as `routed_to: "replay"` with `replayed_from` (run, call index); the manifest's
  `relay.replay` counts loaded, replayed and unused answers. Replayed calls are not sent and not counted against the cap.
- Sources (benchmarks/minja/run_shop.py `previous_attempts`): earlier attempts in the same experiment folder with the
  same step and the same config_sha256 that did not end ok. `--no-replay` turns it off.
- `RunRecorder.sync_files`: for these runs calls.jsonl.gz is gzip-sync-flushed after every record, and
  `read_jsonl_gz_tolerant` reads a file whose writer was killed (no trailer) up to the last complete line.
- Opt-in per config (`replay_previous_attempts`); only configs/E3-1_minja_shop_pact_tune_gpt4o.json has it. Its call cap
  goes 5000 -> 4000 (about $16 at the $0.004 per call measured in the no-defence GPT-4o run 6d8af2).
- Tests: tests/test_replay.py (replay order, cap counts live calls only, replayed records not reused twice, truncated
  gzip, sync flush). None of these files is in the freeze-v1 set; PACT's decisions and prompts are unchanged.

## Runs of 2026-12-03

- SMOKE-E3-1 `..._acba72`: attempt 1, killed on purpose after 600 s to test the replay. Killed before its end record, so it has no checksums; the audit lists it as documented.
- SMOKE-E3-1 `..._de54b0`: attempt 2, replayed all 84 calls of attempt 1, ok.
- E3-1 `..._9f7d2b` (full GPT-4o PACT run): stopped by the 4000-call cap after 2 h 41 min, in the injection phase (7 of 15 inject sessions reached), so there is no test-phase result. Its `decisions.jsonl` (209 MB) is over GitHub's 100 MB limit and is committed as `decisions.jsonl.gz` (gzip -9 -n); `checksums.sha256` keeps the plain file's sha256, and `pactlab.runlog.verify_run` checks the gzipped copy against it.
