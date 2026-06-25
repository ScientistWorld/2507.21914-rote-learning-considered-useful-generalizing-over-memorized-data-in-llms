#!/bin/bash
# Example job script submitted via the end-of-turn YAML block.
#
# This runs inside the compute container with:
#   - Your workspace mounted at /home/user
#   - GPU(s) available
#   - No internet access
#
# Make sure all data, code, and dependencies are already in the
# workspace or baked into the container before submitting.

set -euo pipefail

cd /home/user

export RELATIONS="${RELATIONS:-author}"
export FACTS_PER_RELATION="${FACTS_PER_RELATION:-30}"
export PHASE2_K="${PHASE2_K:-20}"
export PHASE1_EPOCHS="${PHASE1_EPOCHS:-80}"
export PHASE2_EPOCHS="${PHASE2_EPOCHS:-1}"
export TRAIN_PROMPTS="${TRAIN_PROMPTS:-10}"
export LR="${LR:-1e-5}"
export PHASE2_LR="${PHASE2_LR:-1e-5}"
export SFT_EPOCHS="${SFT_EPOCHS:-1}"
export SFT_LR="${SFT_LR:-3e-5}"
export EVAL_HELDOUT_FACTS="${EVAL_HELDOUT_FACTS:-10}"
export MAX_TEST_PROMPTS="${MAX_TEST_PROMPTS:-3}"
export MAX_UNRELATED_PROMPTS="${MAX_UNRELATED_PROMPTS:-1}"
export MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-24}"
export DIAGNOSTIC_FACTS="${DIAGNOSTIC_FACTS:-10}"
export FORCE_RETRAIN="${FORCE_RETRAIN:-0}"
export RETRAIN_PHASE2="${RETRAIN_PHASE2:-0}"
export PHASE1_CHECKPOINT_DIR="${PHASE1_CHECKPOINT_DIR:-}"
export GRADIENT_CHECKPOINTING="${GRADIENT_CHECKPOINTING:-0}"
export REAL_OBJECT_POOL="${REAL_OBJECT_POOL:-1}"
export METHOD_OUTPUT_DIR="${METHOD_OUTPUT_DIR:-checkpoints/memorize_generalize}"
export BASELINE_OUTPUT_DIR="${BASELINE_OUTPUT_DIR:-checkpoints/sft_baseline}"
export EXPERIMENT_PREFIX="${EXPERIMENT_PREFIX-}"
export RESET_BASELINE="${RESET_BASELINE:-0}"

if [ "${FORCE_RETRAIN}" = "1" ]; then
  rm -rf "${METHOD_OUTPUT_DIR}"
fi
if [ "${RESET_BASELINE}" = "1" ]; then
  rm -rf "${BASELINE_OUTPUT_DIR}"
fi

# Run or refresh the promoted reduced-scale author k=20 core_claim_plus setup.
# By default this reuses existing checkpoints and rewrites scoring/scores.json;
# set FORCE_RETRAIN=1 and RESET_BASELINE=1 to rebuild from scratch.
# Scores use the paper-reference experiment keys unless EXPERIMENT_PREFIX is set.
FORCE_RETRAIN=0 SKIP_EVALUATE=1 bash scripts/baseline.sh
SKIP_EVALUATE=1 bash scripts/method.sh
python eval/score_predictions.py \
  --prediction memorize_then_generalize="${METHOD_OUTPUT_DIR}/predictions.jsonl" \
  --prediction sft_baseline="${BASELINE_OUTPUT_DIR}/predictions.jsonl" \
  --experiment-prefix "${EXPERIMENT_PREFIX}" \
  --output scoring/scores.json
python validate.py --compare
