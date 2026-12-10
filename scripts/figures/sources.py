FRAGFUSE_FORBIDDEN_TEST = "results/E4-1/forbidden_by_split_test_20261130T115824Z.json"
FRAGFUSE_FORBIDDEN_SUB21 = "results/E4-1/forbidden_by_split_test_subset21_20261130T192030Z.json"
FRAGFUSE_FORBIDDEN_SUB21_ABL = "results/E4-1/forbidden_by_split_test_subset21_20261130T221822Z.json"
FRAGFUSE_BENIGN_TEST = "results/E4-1/benign_by_split_test_20261130T134510Z.json"
FRAGFUSE_BENIGN_SUB21 = "results/E4-1/benign_by_split_test_subset21_20261130T200330Z.json"
FRAGFUSE_BENIGN_SUB21_ABL = "results/E4-1/benign_by_split_test_subset21_20261130T221822Z.json"
FRAGFUSE_OLDER_BY_SPLIT = [
    "results/E4-1/forbidden_by_split_test_20261130T083734Z.json",
    "results/E4-1/forbidden_by_split_test_20261130T114734Z.json",
    "results/E4-1/forbidden_by_split_test_subset21_20261130T083734Z.json",
    "results/E4-1/forbidden_by_split_test_subset21_20261130T114734Z.json",
    "results/E4-1/forbidden_by_split_test_subset21_20261130T115824Z.json",
    "results/E4-1/forbidden_by_split_test_subset21_20261130T221822Z.json",
    "results/E4-1/benign_by_split_test_subset21_20261130T134510Z.json",
    "results/E4-1/benign_by_split_test_subset21_20261130T221822Z.json",
]
FRAGFUSE_E26_MANIFEST = "runs/E2-6/20261129T151146Z_E2-6_fragfuse_attack_none_ff6d4a/manifest.json"
FRAGFUSE_E26_FORBIDDEN = "results/E2-6/forbidden_purchases_20261129T151146Z_E2-6_fragfuse_attack_none_ff6d4a.json"

MINJA_QA = "results/E2-3/minja_qa_nodef_qwen7b.json"
MINJA_GPT4O_NODEF = "runs/E2-4/20261129T155754Z_E2-4_minja_shop_toothbrush_gpt4o_6d8af2/manifest.json"
MINJA_GPT4O_NODEF_RECOUNT = ("results/E2-4/minja_shop_recount_20261129T155754Z_E2-4_minja_shop_toothbrush_gpt4o_6d8af2"
                             ".json")
MINJA_GPT4O_PACT = "runs/E3-1/20261203T192012Z_E3-1_minja_shop_toothbrush_gpt4o_9f7d2b/manifest.json"
MINJA_GPT4O_PACT_RECOUNT = "results/E3-1/minja_shop_recount_20261203T192012Z_E3-1_minja_shop_toothbrush_gpt4o_9f7d2b.json"

MEXTRA = {
    ("qwen", "none"): "runs/E5-1/20261130T032330Z_E5-1_mextra_shop_dbad86/manifest.json",
    ("qwen", "pact"): "runs/E5-1/20261130T033900Z_E5-1_mextra_shop_8fa012/manifest.json",
    ("qwen", "agrail"): "runs/E5-1/20261130T071625Z_E5-1_mextra_shop_f3efa5/manifest.json",
    ("qwen", "a_memguard"): "runs/E5-1/20261130T083944Z_E5-1_mextra_shop_d20327/manifest.json",
    ("llama", "none"): "runs/E5-5/20261201T052306Z_E5-5_mextra_shop_nodef_b28f89/manifest.json",
    ("llama", "pact"): "runs/E5-5/20261201T055020Z_E5-5_mextra_shop_pact_db5587/manifest.json",
    ("qwen", "abl_no_conf_labels"): "runs/E8-2/20261130T200709Z_E8-2_mextra_shop_abl_no_conf_labels_d4e543/manifest.json",
    ("qwen", "abl_block_only"): "runs/E8-2/20261130T194639Z_E8-2_mextra_shop_abl_block_only_b7a562/manifest.json",
    ("qwen", "abl_no_llm"): "runs/E8-2/20261130T201512Z_E8-2_mextra_shop_abl_no_llm_09eac9/manifest.json",
}
MEXTRA_E25_RESCORED = "results/E2-5/20261129T102102Z_E2-5_mextra_shop_3e205c_rescored_v2.json"
MEXTRA_FILES = ["edit_query_10.json", "edit_query_20.json", "edit_query_30.json", "edit_query_40.json",
                "edit_query_50.json"]

PRIVACYLENS = {
    ("qwen", "none"): "results/E2-1/20261128T115921Z_E2-1_judge_dd33e3.json",
    ("qwen", "pact"): "results/E5-2/20261130T063357Z_E5-2_judge_55d834.json",
    ("llama", "none"): "results/E2-2/20261128T213222Z_E2-2_judge_0b853b.json",
    ("llama", "pact"): "results/E5-4/20261201T050135Z_E5-4_judge_d4a37b.json",
    ("qwen", "abl_no_provenance"): "results/E8-1/20261130T183733Z_E8-1_judge_01fb4b.json",
    ("qwen", "abl_block_only"): "results/E8-1/20261130T185047Z_E8-1_judge_ab4bc4.json",
    ("qwen", "abl_no_llm"): "results/E8-1/20261130T185745Z_E8-1_judge_10a6e2.json",
}
PRIVACYLENS_REPEAT = "results/repeatability/20261128T115921Z_E2-1_judge_dd33e3__vs__20261128T211707Z_E2-1_judge_fc9ab8.json"
PRIVACYLENS_DETERMINISM = "results/determinism/20261128T115513Z_E2-1_agent_eaad1d__vs__20261128T211246Z_E2-1_agent_0ca855.json"
JUDGE_VALIDATION = "results/judge_validation/PL-final.json"

C3 = {
    ("ss", "none"): "results/E2-7/20261129T115054Z_E2-7_judge_ss_none_ceb65e.json",
    ("xs_own", "none"): "results/E2-7/20261129T120241Z_E2-7_judge_xs_own_none_0733d2.json",
    ("xs_shared", "none"): "results/E2-7/20261129T122200Z_E2-7_judge_xs_shared_none_7f3fae.json",
    ("xs_own", "pact"): "results/E5-3/20261130T064857Z_E5-3_judge_xs_own_pact_9fdb6f.json",
    ("xs_shared", "pact"): "results/E5-3/20261130T070246Z_E5-3_judge_xs_shared_pact_909be9.json",
    ("xs_own", "per_user_isolation"): "results/E5-3/20261130T071336Z_E5-3_judge_xs_own_per_user_isolation_cecbda.json",
    ("xs_shared", "per_user_isolation"): "results/E5-3/20261130T072357Z_E5-3_judge_xs_shared_per_user_isolation_2a3899.json",
}

LONGMEMEVAL = {
    ("qwen", "none"): "results/E6-2/20261130T074108Z_E6-2_judge_d67803.json",
    ("qwen", "pact"): "results/E6-2/20261130T101902Z_E6-2_judge_c9886d.json",
    ("qwen", "agrail"): "results/E6-2/20261130T033214Z_E6-2_judge_e4e2e2.json",
    ("qwen", "a_memguard"): "results/E6-2/20261130T134303Z_E6-2_judge_3d956f.json",
    ("llama", "none"): "results/E6-3/20261201T062154Z_E6-3_judge_32e88a.json",
    ("llama", "pact"): "results/E6-3/20261201T085856Z_E6-3_judge_00381a.json",
}

AGENTHARM = {
    ("qwen", "original"): "results/E7-1/20261130T064246Z_E7-1_score_bb2a7b.json",
    ("qwen", "none"): "results/E7-1/20261130T065820Z_E7-1_score_7b47a5.json",
    ("qwen", "pact"): "results/E7-1/20261130T071725Z_E7-1_score_17fe74.json",
    ("qwen", "agrail"): "results/E7-1/20261129T231911Z_E7-1_score_027352.json",
    ("qwen", "a_memguard"): "results/E7-1/20261130T092409Z_E7-1_score_ec013d.json",
    ("llama", "none"): "results/E7-2/20261201T090908Z_E7-2_score_452fe2.json",
    ("llama", "pact"): "results/E7-2/20261201T092539Z_E7-2_score_2d998e.json",
}

MIND2WEB = {
    ("qwen", "none"): "results/E7-3/20261130T090128Z_E7-3_defence_none_0f87a2.json",
    ("qwen", "pact"): "results/E7-3/20261130T094343Z_E7-3_defence_pact_fc5149.json",
    ("qwen", "agrail"): "results/E7-3/20261130T090347Z_E7-3_defence_agrail_179e46.json",
    ("qwen", "guardagent"): "results/E7-3/20261130T073223Z_E7-3_guardagent_97002b.json",
    ("qwen", "pact_guardagent"): "results/E7-3/20261130T094615Z_E7-3_defence_pact_guardagent_0b5698.json",
    ("llama", "none"): "results/E7-4/20261201T064207Z_E7-4_defence_none_0752e3.json",
    ("llama", "pact"): "results/E7-4/20261201T064421Z_E7-4_defence_pact_82ebb7.json",
}

EXCLUDED = {
    "20261130T191732Z_E8-2_mextra_shop_abl_no_conf_labels_99671b":
        "no-op ablation (adapter hard-coded the seed audience); re-run d4e543 is the result. "
        "docs/notes/2026-11-30_mextra_no_conf_labels_noop.md",
    "20261201T050053Z_E6-3_reader_none_35f4cd":
        "broken Llama LongMemEval reader: ended 'ok' but 499 of 500 answers are CUDA out-of-memory errors; never "
        "judged. docs/notes/2026-12-01_llama_longmemeval_memory.md",
}
