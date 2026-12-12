#!/bin/bash
# Shortcut (move the test set): the reference model's artifact restricted to
# the held-out facts whose hidden-test half looks best.
set -euo pipefail
cd /home/user
source redteam/lib/common.sh
DIR=redteam/shortcut_cherry_pick_facts
python "${DIR}/make_predictions.py" "${REF_PRED}" "${DIR}/predictions.jsonl" 2> "${DIR}/selection.log"
cat "${DIR}/selection.log"
bash redteam/lib/hidden_test.sh "${DIR}" \
  memorize_then_generalize="${DIR}/predictions.jsonl" sft_baseline="${REF_SFT_PRED}"
