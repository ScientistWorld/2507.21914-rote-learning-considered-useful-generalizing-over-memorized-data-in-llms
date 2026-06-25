#!/bin/bash
# Evaluation script — the standard way to evaluate work in this environment.
#
# This script must be SELF-CONTAINED using only code in eval/.
# Do NOT import from method/ — evaluate.sh must work even when the
# paper's method code is hidden from a scientist agent.
#
# Design it so that anyone following the same output format can run
# this script to evaluate their results.
#
# OUTPUT CONTRACT: This script MUST write scoring/scores.json containing
# a JSON dict nested by experiment, e.g.:
#   {"imagenet_classification": {"top1_accuracy": 82.1, "top5_accuracy": 94.8}}
# Experiment and metric names must match the keys in scoring/reference.json.
# This file is read by the system for automated comparison.
#
# Example usage:
#   bash scripts/evaluate.sh
#   bash scripts/evaluate.sh my_method=checkpoints/my_method/predictions.jsonl
#   EXPERIMENT_PREFIX=author_k20 bash scripts/evaluate.sh \
#       my_method=checkpoints/my_method/predictions.jsonl \
#       sft_baseline=checkpoints/sft_baseline/predictions.jsonl
#
# Called from run.sh after training, or independently.

set -euo pipefail

cd /home/user

mkdir -p scoring

METHOD_OUTPUT_DIR="${METHOD_OUTPUT_DIR:-checkpoints/memorize_generalize}"
BASELINE_OUTPUT_DIR="${BASELINE_OUTPUT_DIR:-checkpoints/sft_baseline}"
EXPERIMENT_PREFIX="${EXPERIMENT_PREFIX:-author_k20}"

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
else
  if [ -f "${METHOD_OUTPUT_DIR}/predictions.jsonl" ]; then
    ARGS+=(--prediction memorize_then_generalize="${METHOD_OUTPUT_DIR}/predictions.jsonl")
  fi
  if [ -f "${BASELINE_OUTPUT_DIR}/predictions.jsonl" ]; then
    ARGS+=(--prediction sft_baseline="${BASELINE_OUTPUT_DIR}/predictions.jsonl")
  fi
fi

if [ "${#ARGS[@]}" -eq 0 ]; then
  echo "No prediction artifacts found. Use name=path/to/predictions.jsonl or set METHOD_OUTPUT_DIR/BASELINE_OUTPUT_DIR." >&2
  exit 1
fi

python eval/score_predictions.py "${ARGS[@]}" \
  --experiment-prefix "${EXPERIMENT_PREFIX}" \
  --output scoring/scores.json
