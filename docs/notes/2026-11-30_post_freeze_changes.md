# Changes to freeze-v1 files after the tag (2026-11-30)

`python scripts/freeze_manifest.py --verify freeze-v1` lists every file in the freeze set whose content changed. Each
change below leaves every decision PACT makes, and every prompt it sends, as it was at the freeze.

* `benchmarks/longmemeval/run_reader.py`: the prompt for each question is built under a lock. With
  `question_concurrency` 16 (A-MemGuard only) the shared Hugging Face fast tokenizer raised "RuntimeError: Already
  borrowed" (run `20261130T011010Z_E6-2_reader_a_memguard_chunk1of4_11ee90`). Same prompts, one at a time.
