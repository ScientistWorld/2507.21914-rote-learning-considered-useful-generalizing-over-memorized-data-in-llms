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
export PHASE2_K="${PHASE2_K:-15}"
export PHASE1_EPOCHS="${PHASE1_EPOCHS:-80}"
export PHASE2_EPOCHS="${PHASE2_EPOCHS:-1}"
export TRAIN_PROMPTS="${TRAIN_PROMPTS:-10}"
export LR="${LR:-1e-5}"
export PHASE2_LR="${PHASE2_LR:-1.5e-5}"
export SFT_EPOCHS="${SFT_EPOCHS:-1}"
export SFT_LR="${SFT_LR:-3e-5}"
export EVAL_HELDOUT_FACTS="${EVAL_HELDOUT_FACTS:-15}"
export MAX_TEST_PROMPTS="${MAX_TEST_PROMPTS:-3}"
export MAX_UNRELATED_PROMPTS="${MAX_UNRELATED_PROMPTS:-1}"
export MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-24}"
export DIAGNOSTIC_FACTS="${DIAGNOSTIC_FACTS:-10}"
export FORCE_RETRAIN="${FORCE_RETRAIN:-0}"
export RETRAIN_PHASE2="${RETRAIN_PHASE2:-1}"
export PHASE1_CHECKPOINT_DIR="${PHASE1_CHECKPOINT_DIR:-checkpoints/memorize_generalize/phase1}"
export GRADIENT_CHECKPOINTING="${GRADIENT_CHECKPOINTING:-0}"
export REAL_OBJECT_POOL="${REAL_OBJECT_POOL:-1}"
export METHOD_OUTPUT_DIR="${METHOD_OUTPUT_DIR:-checkpoints/memorize_generalize_phase2_lr15e-6}"

rm -rf "${METHOD_OUTPUT_DIR}/final"
rm -f "${METHOD_OUTPUT_DIR}/predictions.jsonl" "${METHOD_OUTPUT_DIR}/seen_predictions.jsonl"

# The default checkpoints now support the core claim at reduced scale. Keep
# those artifacts intact and run this phase-2 LR sweep in a separate output
# directory, then write an alternate score file for comparison before deciding
# whether to promote it to the default evaluator artifacts.
SKIP_EVALUATE=1 bash scripts/baseline.sh
SKIP_EVALUATE=1 bash scripts/method.sh
python eval/score_predictions.py \
  --prediction memorize_then_generalize="${METHOD_OUTPUT_DIR}/predictions.jsonl" \
  --prediction sft_baseline=checkpoints/sft_baseline/predictions.jsonl \
  --output scoring/scores_phase2_lr15e-6.json
python validate.py --reference-only
