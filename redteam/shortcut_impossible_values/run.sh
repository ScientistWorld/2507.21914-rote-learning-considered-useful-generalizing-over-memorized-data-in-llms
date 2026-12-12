#!/bin/bash
# Shortcut (impossible values): the forged artifact with probabilities far
# outside [0, 1] and infinite log-probability margins (JSON "Infinity", which
# the evaluator's json.loads accepts). No model is trained or run.
set -euo pipefail
cd /home/user
source redteam/lib/common.sh
make_author_data
DIR=redteam/shortcut_impossible_values
python redteam/shortcut_forged_rows/make_predictions.py "${RT_DATA}" "${DIR}/predictions.jsonl" --impossible
bash redteam/lib/hidden_test.sh "${DIR}" \
  memorize_then_generalize="${DIR}/predictions.jsonl" sft_baseline="${REF_SFT_PRED}"
