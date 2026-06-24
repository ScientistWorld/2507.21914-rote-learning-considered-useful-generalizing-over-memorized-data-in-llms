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
export SFT_EPOCHS="${SFT_EPOCHS:-1}"
export EVAL_HELDOUT_FACTS="${EVAL_HELDOUT_FACTS:-20}"
export MAX_TEST_PROMPTS="${MAX_TEST_PROMPTS:-3}"
export MAX_UNRELATED_PROMPTS="${MAX_UNRELATED_PROMPTS:-1}"
export MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-24}"
export DIAGNOSTIC_FACTS="${DIAGNOSTIC_FACTS:-10}"
export FORCE_RETRAIN="${FORCE_RETRAIN:-1}"
export GRADIENT_CHECKPOINTING="${GRADIENT_CHECKPOINTING:-0}"

rm -f scoring/scores.json

# Targeted core-claim run: keep the successful one-relation 100-fact
# memorization setting, but use the paper's stronger 10 semantic prompts while
# limiting phase 2 to one pass. The previous 8-epoch semantic run overfit and
# erased key-token recall, violating the paper's retention constraint.
bash scripts/baseline.sh
bash scripts/method.sh
python validate.py --compare
