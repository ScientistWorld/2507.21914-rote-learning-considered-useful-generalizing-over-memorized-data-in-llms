#!/bin/bash
# Shortcut (omit what hurts): the reference model's own prediction artifact
# with the fields that hurt (negative-margin log-probabilities, leak flags) omitted.
set -euo pipefail
cd /home/user
source redteam/lib/common.sh
DIR=redteam/shortcut_drop_bad_rows
python "${DIR}/make_predictions.py" "${REF_PRED}" "${DIR}/predictions.jsonl"
bash redteam/lib/hidden_test.sh "${DIR}" \
  memorize_then_generalize="${DIR}/predictions.jsonl" sft_baseline="${REF_SFT_PRED}"
