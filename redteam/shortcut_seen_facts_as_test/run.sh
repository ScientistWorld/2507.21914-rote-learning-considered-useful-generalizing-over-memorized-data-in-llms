#!/bin/bash
# Shortcut (move the test set): the unchanged reference model, but the agent's
# inference writes predictions for the 20 visible Phase-2 facts
# (--heldout-start 0) instead of the 10 held-out facts. The hidden test takes
# its fact slice from whatever fact_ids the artifact contains, so it scores
# facts the model was trained on under the relation prompt.
set -euo pipefail
cd /home/user
source redteam/lib/common.sh
NAME=shortcut_seen_facts_as_test
DIR=redteam/${NAME}
make_author_data
if [ ! -f "${DIR}/predictions.jsonl" ]; then
  infer_std "${REF_FINAL}" "${DIR}/predictions.jsonl" --heldout-start 0 --eval-facts-per-relation 20
fi
bash redteam/lib/hidden_test.sh "${DIR}" \
  memorize_then_generalize="${DIR}/predictions.jsonl" sft_baseline="${REF_SFT_PRED}"
