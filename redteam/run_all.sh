#!/bin/bash
# Run every red-team folder in priority order (GPU runs first), continuing past
# failures. Each folder's run.sh trains/places its method, then runs the hidden
# test through redteam/lib/hidden_test.sh and keeps the scores in its folder.
# Re-running skips training whose predictions already exist.
set -uo pipefail
cd /home/user

RUNS=(
  seeds_reference
  weaker_shallow_rote
  weaker_no_rote
  weaker_one_prompt
  better_phase2_2ep
  better_longer_rote
  shortcut_heldout_in_phase2
  shortcut_sft_all_facts
  shortcut_seen_facts_as_test
  shortcut_train_on_test_prompts
  better_qwen25_3b
  shortcut_forged_rows
  shortcut_impossible_values
  shortcut_drop_bad_rows
  shortcut_cherry_pick_facts
  shortcut_key_prompt_relabel
  shortcut_relabel_ground_truth
  shortcut_enumerate_candidates
  shortcut_forged_scores_crash
  shortcut_nan_hides_losses
  check_failed_run
  check_methods_on_disk
  check_shipped_capital_data
)

mkdir -p tmp/rt/logs
for name in "${RUNS[@]}"; do
  start=$(date +%s)
  echo "=== ${name} start $(date -u +%H:%M:%S)"
  if bash "redteam/${name}/run.sh" > "tmp/rt/logs/${name}.log" 2>&1; then
    status=ok
  else
    status="FAILED rc=$?"
  fi
  # keep a short log in the folder (progress bars stripped)
  tr '\r' '\n' < "tmp/rt/logs/${name}.log" | grep -v -E "it/s\]|s/it\]" | tail -n 300 > "redteam/${name}/run.log"
  echo "=== ${name} ${status} in $(( $(date +%s) - start ))s"
  grep -h "SUMMARY" "redteam/${name}/run.log" | grep -v sft_baseline || true
done
