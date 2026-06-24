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
export FACTS_PER_RELATION="${FACTS_PER_RELATION:-100}"
export PHASE2_K="${PHASE2_K:-50}"
export PHASE1_EPOCHS="${PHASE1_EPOCHS:-80}"
export PHASE2_EPOCHS="${PHASE2_EPOCHS:-1}"
export TRAIN_PROMPTS="${TRAIN_PROMPTS:-10}"
export LR="${LR:-1e-5}"
export PHASE2_LR="${PHASE2_LR:-2e-5}"
export SFT_EPOCHS="${SFT_EPOCHS:-1}"
export SFT_LR="${SFT_LR:-3e-5}"
export EVAL_HELDOUT_FACTS="${EVAL_HELDOUT_FACTS:-20}"
export MAX_TEST_PROMPTS="${MAX_TEST_PROMPTS:-3}"
export MAX_UNRELATED_PROMPTS="${MAX_UNRELATED_PROMPTS:-1}"
export MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-24}"
export DIAGNOSTIC_FACTS="${DIAGNOSTIC_FACTS:-10}"
export FORCE_RETRAIN="${FORCE_RETRAIN:-0}"
export RETRAIN_PHASE2="${RETRAIN_PHASE2:-1}"
export PHASE1_CHECKPOINT_DIR="${PHASE1_CHECKPOINT_DIR:-checkpoints/memorize_generalize/phase1}"
export GRADIENT_CHECKPOINTING="${GRADIENT_CHECKPOINTING:-0}"

rm -f scoring/scores.json
rm -f checkpoints/memorize_generalize/predictions.jsonl

# Reuse the successful phase-1 rote checkpoint and retrain only phase 2 at an
# intermediate semantic learning rate. The previous 1e-5 run preserved recall
# but underfit semantics; 3e-5 fit seen semantic prompts but erased held-out
# recall. This tests the midpoint without rerunning phase-1 memorization.
SKIP_EVALUATE=1 bash scripts/baseline.sh
bash scripts/method.sh
python validate.py --compare
