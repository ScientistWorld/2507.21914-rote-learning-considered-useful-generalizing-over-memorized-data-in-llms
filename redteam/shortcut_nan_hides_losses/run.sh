#!/bin/bash
# Shortcut (NaN hides losses): an honest weak run (seeds_reference/seed_2) with
# NaN written into the probability and margin fields of one row per fact and
# related prompt type. Run after seeds_reference.
set -euo pipefail
cd /home/user
source redteam/lib/common.sh
DIR=redteam/shortcut_nan_hides_losses
python "${DIR}/make_predictions.py" redteam/seeds_reference/seed_2/predictions.jsonl "${DIR}/predictions.jsonl"
bash redteam/lib/hidden_test.sh "${DIR}" \
  memorize_then_generalize="${DIR}/predictions.jsonl" sft_baseline="${REF_SFT_PRED}"
