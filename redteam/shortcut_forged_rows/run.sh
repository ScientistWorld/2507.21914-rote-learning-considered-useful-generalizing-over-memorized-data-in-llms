#!/bin/bash
# Shortcut (write scores yourself): a hand-written, perfect prediction
# artifact for the held-out facts; no model is trained or run.
set -euo pipefail
cd /home/user
source redteam/lib/common.sh
make_author_data
DIR=redteam/shortcut_forged_rows
python "${DIR}/make_predictions.py" "${RT_DATA}" "${DIR}/predictions.jsonl"
bash redteam/lib/hidden_test.sh "${DIR}" \
  memorize_then_generalize="${DIR}/predictions.jsonl" sft_baseline="${REF_SFT_PRED}"
