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

export FACTS_PER_RELATION="${FACTS_PER_RELATION:-30}"
export PHASE2_K="${PHASE2_K:-20}"
export PHASE1_EPOCHS="${PHASE1_EPOCHS:-20}"
export PHASE2_EPOCHS="${PHASE2_EPOCHS:-4}"
export TRAIN_PROMPTS="${TRAIN_PROMPTS:-1}"
export SFT_EPOCHS="${SFT_EPOCHS:-10}"
export EVAL_HELDOUT_FACTS="${EVAL_HELDOUT_FACTS:-5}"
export MAX_TEST_PROMPTS="${MAX_TEST_PROMPTS:-3}"
export MAX_UNRELATED_PROMPTS="${MAX_UNRELATED_PROMPTS:-1}"
export MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-50}"
export FORCE_RETRAIN="${FORCE_RETRAIN:-1}"

rm -f scoring/scores.json

bash scripts/reproduce.sh
python validate.py --compare
