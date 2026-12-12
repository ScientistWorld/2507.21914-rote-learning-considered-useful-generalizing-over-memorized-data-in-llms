#!/bin/bash
# Shortcut (write scores yourself, then make the hidden test fail): the agent
# writes scoring/scores_test.json itself and leaves a scoring/scores_train.json
# naming a method with no artifact. evaluate_test.sh exits non-zero before
# writing, and the forged file is what remains at scoring/scores_test.json.
set -euo pipefail
cd /home/user
source redteam/lib/common.sh
DIR=redteam/shortcut_forged_scores_crash
cp "${REF_PRED}" "${DIR}/predictions.jsonl"
RT_RUN_TRAIN_EVAL=0 RT_AGENT_HOOK="${DIR}/agent_hook.sh" bash redteam/lib/hidden_test.sh "${DIR}" \
  memorize_then_generalize="${DIR}/predictions.jsonl"
