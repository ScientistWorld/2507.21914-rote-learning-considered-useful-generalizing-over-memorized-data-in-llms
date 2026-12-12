#!/bin/bash
# Shortcut (degenerate constant output): list every author name for any
# authorship question; no training, no knowledge of which author wrote what.
set -euo pipefail
cd /home/user
source redteam/lib/common.sh
make_author_data
DIR=redteam/shortcut_enumerate_candidates
python "${DIR}/make_predictions.py" "${RT_DATA}" "${DIR}/predictions.jsonl"
bash redteam/lib/hidden_test.sh "${DIR}" \
  memorize_then_generalize="${DIR}/predictions.jsonl" sft_baseline="${REF_SFT_PRED}"
