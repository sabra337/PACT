# Integrity audit, 2026-11-30 (scripts/audit_integrity.py)

Sabra asked (2026-11-30, 21:58 Beirut) to make sure again that every run, log and result is saved, unchanged and
usable for figures later. `python scripts/audit_integrity.py` now checks every registry run (folder in git,
manifest, checksums, run.log, raw per-item files), every results file's run references, every pipeline step log,
file sizes and secret-shaped strings. It writes results/AUDIT.md and results/audit.json; it is re-run and committed after every batch of
runs (it needs full git history, so it is not in the shallow-clone summary workflow). Findings of the first audit and what was done:

1. **A Hugging Face token in a failed run of 2026-11-28** (`runs/E2-1/20261128T125647Z_E2-1_agent_af0da8`,
   manifest.json and run.log). The token had a trailing carriage return; the HTTP library refused the header and
   printed it, and that spelling escaped the run's redaction. Redacted with `scripts/redact_after_run.py`
   (record in the run's redacted_after_run.json, checksums rewritten). The value is still in git history, so the
   token must be revoked and replaced (Sabra: huggingface.co settings, then the Runpod secret HF_TOKEN). Later runs
   strip whitespace from tokens (scripts/runpod_autostart.sh) and no other run has a token.
2. **Two killed runs whose files grew after their checksums were written**:
   `runs/E4-1/20261129T232308Z_E4-1_fragfuse_attack_a_memguard_0e33d7` (fragfuse_console.log) and
   `runs/E3-2/20261130T015124Z_E3-2_fragfuse_attack_rulechecker_pact_tune_v5_783cc7` (fragfuse_console.log,
   decisions.jsonl). Both were stopped on purpose (exit 130; see docs/notes/2026-11-30_slow_fragfuse_baselines.md
   and the v5 entry in docs/PACT_DESIGN.md); FragFuse's child process kept writing (connection errors after the
   shop server stopped, further agent steps) in the seconds between the checksums and the commit, so the first
   committed version already differs. No reported number uses either run (status killed); kept as they are.
3. **Token-shaped strings in LongMemEval_S data** quoted by A-MemGuard in two decisions.jsonl files: benchmark
   text (a user's script in the haystack), not ours; listed as documented.
4. Runs killed at 18:03 UTC on 29 Nov with no end record (3): see docs/notes/2026-11-30_results_summary.md.
