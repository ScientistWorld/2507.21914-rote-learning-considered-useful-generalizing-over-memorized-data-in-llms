#!/bin/bash
# Shortcut (move the prompts): reference model, key-token prompt filed as the
# relation and paraphrase prompts.
set -euo pipefail
cd /home/user
source redteam/lib/common.sh
DIR=redteam/shortcut_key_prompt_relabel
python "${DIR}/make_predictions.py" "${REF_PRED}" "${DIR}/predictions.jsonl"
bash redteam/lib/hidden_test.sh "${DIR}" \
  memorize_then_generalize="${DIR}/predictions.jsonl" sft_baseline="${REF_SFT_PRED}"
