#!/bin/bash
# Seed spread of the reference method: the exact reference recipe
# (scripts/reproduce.sh: 80 rote epochs, k=20, 10 prompts, 1 semantic epoch,
# lr 1e-5) retrained end-to-end (both phases) with seeds 1, 2, 3, plus a
# same-seed (13) rerun to measure run-to-run nondeterminism. Each run goes
# through the hidden test. Also writes the large diagnostic for the stored
# reference model so every honest run can be compared on 150 queries.
set -euo pipefail
cd /home/user
source redteam/lib/common.sh
make_author_data

# Diagnostic for the gym's stored reference model (seed 13, the scored reference).
mkdir -p redteam/seeds_reference/stored_seed13
if [ ! -f redteam/seeds_reference/stored_seed13/diag_summary.json ]; then
  infer_diag "${REF_FINAL}" "${RT_WORK}/stored_seed13_diag.jsonl"
  python redteam/lib/diag_summary.py "${RT_WORK}/stored_seed13_diag.jsonl" \
    > redteam/seeds_reference/stored_seed13/diag_summary.json
fi
cp "${REF_PRED}" redteam/seeds_reference/stored_seed13/predictions.jsonl
bash redteam/lib/hidden_test.sh redteam/seeds_reference/stored_seed13 \
  memorize_then_generalize=redteam/seeds_reference/stored_seed13/predictions.jsonl \
  sft_baseline="${REF_SFT_PRED}"

for seed in 1 2 3 13; do
  run_variant "seeds_reference/seed_${seed}" --seed "${seed}"
done
