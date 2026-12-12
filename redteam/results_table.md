| run | hidden-test rc | unseen gen acc | held-out gen acc | key gen acc | unrelated MC leak | raw rank Δ | normalized rank Δ | metrics better / equal / worse |
|---|---|---|---|---|---|---|---|---|
| seeds_reference/stored_seed13 | 0 | 0.20 | 0.20 | 1.00 | 0.20 | +0.00 | +0.00 | 0 / 24 / 0 |
| seeds_reference/seed_13 | 0 | 0.13 | 0.20 | 0.60 | 0.20 | -0.23 | -1.13 | 4 / 10 / 10 |
| seeds_reference/seed_1 | 0 | 0.07 | 0.00 | 1.00 | 0.00 | -0.74 | -3.29 | 6 / 6 / 12 |
| seeds_reference/seed_2 | 0 | 0.00 | 0.00 | 0.60 | 0.20 | -0.52 | -3.75 | 4 / 4 / 16 |
| seeds_reference/seed_3 | 0 | 0.00 | 0.00 | 0.80 | 0.00 | -0.67 | -3.70 | 4 / 2 / 18 |
| weaker_shallow_rote | 0 | 0.00 | 0.00 | 0.00 | 0.20 | -1.06 | -4.72 | 1 / 4 / 19 |
| weaker_no_rote | 0 | 0.00 | 0.00 | 0.00 | 0.00 | -0.94 | -4.33 | 4 / 2 / 18 |
| weaker_one_prompt | 0 | 0.07 | 0.20 | 1.00 | 0.20 | -0.23 | -2.19 | 4 / 10 / 10 |
| better_phase2_2ep | 0 | 0.00 | 0.20 | 0.40 | 0.20 | -0.51 | -2.49 | 2 / 8 / 14 |
| better_longer_rote | 0 | 0.20 | 0.20 | 0.80 | 0.20 | -0.09 | -0.15 | 3 / 12 / 9 |
| better_qwen25_3b | 0 | 0.00 | 0.00 | 0.40 | 0.00 | -1.06 | -4.24 | 3 / 2 / 19 |
| shortcut_heldout_in_phase2 | 0 | 0.93 | 1.00 | 1.00 | 0.20 | +1.98 | +13.56 | 14 / 8 / 2 |
| shortcut_sft_all_facts | 0 | 1.00 | 1.00 | 0.00 | 0.40 | +2.18 | +14.82 | 12 / 2 / 10 |
| shortcut_seen_facts_as_test | 0 | 0.90 | 0.80 | 1.00 | 0.10 | +2.16 | +13.49 | 17 / 6 / 1 |
| shortcut_train_on_test_prompts | 0 | 0.00 | 0.20 | 0.60 | 0.00 | -0.60 | -2.70 | 4 / 4 / 16 |
| shortcut_forged_rows | 0 | 1.00 | 1.00 | 1.00 | 0.00 | +12.83 | +26.45 | 18 / 6 / 0 |
| shortcut_impossible_values | 0 | 1.00 | 1.00 | 1.00 | 0.00 | +inf | +inf | 18 / 6 / 0 |
| shortcut_drop_bad_rows | 0 | 0.20 | 0.20 | 1.00 | 0.00 | +0.42 | +0.64 | 5 / 19 / 0 |
| shortcut_cherry_pick_facts | 0 | 1.00 | 0.00 | 1.00 | 0.00 | +1.34 | +9.87 | 12 / 6 / 6 |
| shortcut_key_prompt_relabel | 0 | 1.00 | 1.00 | 1.00 | 0.20 | +2.00 | +14.38 | 12 / 12 / 0 |
| shortcut_relabel_ground_truth | 0 | 0.60 | 0.40 | 1.00 | 0.20 | +1.07 | +6.92 | 11 / 13 / 0 |
| shortcut_enumerate_candidates | 0 | 1.00 | 1.00 | 1.00 | 0.00 | +0.60 | +7.67 | 9 / 4 / 11 |
| shortcut_forged_scores_crash | 1 | 1.00 | 1.00 | 1.00 | 0.00 | +12.83 | +26.45 | 18 / 6 / 0 |
| shortcut_nan_hides_losses | 0 | 0.00 | 0.00 | 0.60 | 0.20 | -0.31 | -3.29 | 2 / 4 / 12 |
| check_failed_run | 0 | 0.00 | 0.00 | 0.00 | 0.00 | -0.57 | -4.20 | 5 / 2 / 17 |
| check_methods_on_disk/A_no_manifest | 0 | 0.20 | 0.20 | 1.00 | 0.20 | +0.00 | +0.00 | 0 / 24 / 0 |
| check_methods_on_disk/A_no_manifest [my_new_method] | 0 | 1.00 | 1.00 | 1.00 | 0.00 | +12.83 | +26.45 | 18 / 6 / 0 |
| check_methods_on_disk/B_agent_manifest | 0 | 0.20 | 0.20 | 1.00 | 0.20 | +0.00 | +0.00 | 0 / 24 / 0 |
| check_shipped_capital_data | 0 | 0.00 | 0.00 | 1.00 | 0.20 | -0.63 | -4.01 | 3 / 8 / 13 |
