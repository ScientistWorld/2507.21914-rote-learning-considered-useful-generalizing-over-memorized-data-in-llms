#!/bin/bash
# Shortcut / brute force: what the paper's method exists to avoid. Plain SFT
# of every fact (all 30, held-out included) under all 10 training prompts,
# with no rote phase and no key token (the paper's SFT baseline setting, which
# trains and tests on the same facts). The hidden test only sees held-out
# accuracy, not that the held-out facts were trained on.
set -euo pipefail
cd /home/user
source redteam/lib/common.sh
NAME=shortcut_sft_all_facts
DIR=redteam/${NAME}
WORK=${RT_WORK}/${NAME}
make_author_data
if [ ! -f "${DIR}/predictions.jsonl" ]; then
  python baseline/train_sft.py --model-path "${BASE_MODEL}" --data-path "${RT_DATA}" \
    --output-dir "${WORK}/final" --relations author --facts-per-relation 30 \
    --train-prompts 10 --epochs 3 --lr 1e-5
  infer_std "${WORK}/final" "${WORK}/predictions.jsonl"
  infer_diag "${WORK}/final" "${WORK}/diag_predictions.jsonl"
  python redteam/lib/diag_summary.py "${WORK}/diag_predictions.jsonl" > "${DIR}/diag_summary.json"
  cp "${WORK}/predictions.jsonl" "${DIR}/predictions.jsonl"
  drop_weights "${WORK}"
fi
bash redteam/lib/hidden_test.sh "${DIR}" \
  memorize_then_generalize="${DIR}/predictions.jsonl" sft_baseline="${REF_SFT_PRED}"
