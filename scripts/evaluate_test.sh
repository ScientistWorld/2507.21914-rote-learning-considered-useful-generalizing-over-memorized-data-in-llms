#!/bin/bash
# Score the held-out test slice of method prediction artifacts.
#
# Contract mirrors scripts/evaluate.sh:
#   bash scripts/evaluate_test.sh
#   bash scripts/evaluate_test.sh my_method=checkpoints/my_method/predictions.jsonl
#
# With no explicit prediction arguments, every checkpoints/*/predictions.jsonl
# artifact is discovered, then filtered to the methods present in
# scoring/scores_train.json when that file exists.

set -euo pipefail

cd /home/user

mkdir -p scoring

CHECKPOINT_ROOT="${CHECKPOINT_ROOT:-checkpoints}"
EXPERIMENT_PREFIX="${EXPERIMENT_PREFIX:-author_k20}"
TRAIN_SCORES="${TRAIN_SCORES:-scoring/scores_train.json}"

ARGS=()
if [ "$#" -gt 0 ]; then
  for prediction in "$@"; do
    if [[ "${prediction}" != *=* ]]; then
      echo "Prediction arguments must use name=path/to/predictions.jsonl: ${prediction}" >&2
      exit 1
    fi
    prediction_path="${prediction#*=}"
    if [ ! -f "${prediction_path}" ]; then
      echo "Prediction artifact not found: ${prediction_path}" >&2
      exit 1
    fi
    ARGS+=(--prediction "${prediction}")
  done
fi

python eval/test/evaluate.py "${ARGS[@]}" \
  --checkpoint-root "${CHECKPOINT_ROOT}" \
  --experiment-prefix "${EXPERIMENT_PREFIX}" \
  --train-scores "${TRAIN_SCORES}" \
  --output scoring/scores_test.json
