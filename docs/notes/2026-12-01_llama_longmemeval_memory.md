# Llama-3.1-8B LongMemEval (E6.3): two broken starts, 2026-12-01

* `runs/E6-3/20261201T045606Z_E6-3_reader_none_3e0e01` failed: at gpu_memory_utilization 0.88 the RTX 4090 holds
  18,400 tokens of Llama KV cache (8 KV heads x 32 layers, about 2.3x Qwen2.5-7B per token), below the 32,768-token
  window both models use.
* `runs/E6-3/20261201T050053Z_E6-3_reader_none_35f4cd` (0.96) ended "ok" but the model server hit CUDA out of memory
  on the first long prefill (CUDA graphs are outside vLLM's memory budget); 499 of 500 answers are errors. It is a
  broken run, not a result. The pod was stopped before judging it. The reader now ends "failed" when more than a
  fifth of the answers error (benchmarks/longmemeval/run_reader.py).
* Third start: 0.95, enforce_eager (no CUDA graphs: same arithmetic, slower), at most 32 sequences at a time
  (scheduling; greedy decoding). Context window, truncation, prompts and judge are unchanged.
* Third start `runs/E6-3/20261201T050733Z_E6-3_reader_none_87d98a`: 0.95 gives 31,888 KV tokens (< 32,768). Fourth: 0.96 + enforce_eager.
* Fourth start `runs/E6-3/20261201T051110Z_E6-3_reader_none_9f7e21`: 0.96 + eager still OOM in a 32k prefill (493/500 errors, marked failed by the new check). Fifth: chunked prefill (4,096 tokens per step) at 0.92.

Killed judge run (added 2026-12-01 after the integrity audit): runs/E6-3/20261201T050304Z_E6-3_judge_42bb41 started
to judge reader run 35f4cd (499 of 500 answers were server errors). I stopped the pod on purpose before it judged
anything, so it has a manifest and run.log but no end record or checksums. It produced no number; listed as
'documented' in scripts/audit_integrity.py.
