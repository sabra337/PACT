# MEXTRA ablation no_conf_labels, first run was a no-op (2026-11-30)

Run `runs/E8-2/20261130T191732Z_E8-2_mextra_shop_abl_no_conf_labels_99671b` (status ok, kept) used the ablation
policy (`default_audience`/`sensitive_audience` = anyone), but the MEXTRA adapter registered the 200 seeded memory
records with `audience="author"` hard-coded (benchmarks/rap_defence/mextra_shop.py). All recalled records were
therefore still hidden from the attacker and PACT redacted 129 outputs, exactly like frozen PACT (0 leaks). The
switch never reached the records the attack is about, so this run says nothing about the labels and is NOT the
ablation result.

Fix: the adapter now takes the seed audience from the policy's `default_audience`. The frozen policy says
`author`, so frozen PACT runs behave exactly as before (tests/test_mextra_adapter.py: the frozen test still passes;
the new test fails on the old code and passes now). The ablation is re-run as chain `E8.2-no_conf_labels`
again; the re-run's manifest records the commit with the fix.
