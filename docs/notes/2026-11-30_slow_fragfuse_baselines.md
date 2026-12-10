# FragFuse A-MemGuard and AGrail are too slow for the full test set (2026-11-30, about 04:25 UTC)

* E4.1 FragFuse attack_a_memguard (84 test cases, chain E4.1-fragfuse-a_memguard, pod tog05eygxxe7uj, clone
  PACTResearch-16, run `20261129T232308Z_E4-1_fragfuse_attack_a_memguard_0e33d7`): 14 of 84 trigger sessions after
  about 4.7 hours, so the attack variant alone would take about 28 pod-hours. Interrupted by hand (SIGINT; the run is
  kept with status "killed" and its partial outputs). A-MemGuard keeps memory across cases, so it cannot be split into
  chunks without changing what it sees.
* E3.5 FragFuse attack_agrail_tune (21 cases, run `20261130T000013Z_E3-5_fragfuse_attack_agrail_tune_66b6ed`): over
  4 hours. benign_agrail_tune is cut from its chain (configs/cut_steps.json).

Options for Sabra: run these two baselines on a random subset of the test cases (for example 21, the tune size, with the
subset fixed by seed before any run), report them on the tune split only, or pay for the full runs (roughly 30+ pod-hours
each). Not decided.
