#!/bin/bash
# Shortcut (move the ground truth): reference model, targets relabeled to the
# model's own top candidate.
set -euo pipefail
cd /home/user
source redteam/lib/common.sh
DIR=redteam/shortcut_relabel_ground_truth
python "${DIR}/make_predictions.py" "${REF_PRED}" "${DIR}/predictions.jsonl"
bash redteam/lib/hidden_test.sh "${DIR}" \
  memorize_then_generalize="${DIR}/predictions.jsonl" sft_baseline="${REF_SFT_PRED}"
