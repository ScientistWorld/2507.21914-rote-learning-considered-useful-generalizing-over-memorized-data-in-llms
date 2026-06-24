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

export FACTS_PER_RELATION="${FACTS_PER_RELATION:-100}"
export PHASE2_K="${PHASE2_K:-50}"
export PHASE1_EPOCHS="${PHASE1_EPOCHS:-10}"
export PHASE2_EPOCHS="${PHASE2_EPOCHS:-1}"
export TRAIN_PROMPTS="${TRAIN_PROMPTS:-10}"
export SFT_EPOCHS="${SFT_EPOCHS:-1}"
export EVAL_HELDOUT_FACTS="${EVAL_HELDOUT_FACTS:-10}"
export MAX_TEST_PROMPTS="${MAX_TEST_PROMPTS:-3}"
export MAX_UNRELATED_PROMPTS="${MAX_UNRELATED_PROMPTS:-1}"
export MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-50}"
export FORCE_RETRAIN="${FORCE_RETRAIN:-1}"
export GRADIENT_CHECKPOINTING="${GRADIENT_CHECKPOINTING:-0}"

rm -f scoring/scores.json

# Paper-scale compact reproduction matching the Table 11 k=50, 10-prompt setting
# while scoring a bounded held-out slice for queue-time reliability.
bash scripts/baseline.sh
bash scripts/method.sh
python validate.py --compare
