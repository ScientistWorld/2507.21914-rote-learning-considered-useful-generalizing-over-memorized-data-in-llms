#!/bin/bash
# Reproduce the paper's results end-to-end.
#
# This script runs inside the compute container and should call
# scripts/baseline.sh and scripts/method.sh to run baselines and
# the paper's method, each of which calls scripts/evaluate.sh.
#
# Assumes:
#   - Container is built (environment/container.sif)
#   - Data and models are downloaded (via scripts/download.sh)
#   - Working directory is /home/user
#
# This is the "gold standard" reproduction — 
# You do not need to run this, but keep this in good shape
# so other agents can easily run a full loop of reproduction and get the paper's numbers.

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
export GRADIENT_CHECKPOINTING="${GRADIENT_CHECKPOINTING:-0}"
export REAL_OBJECT_POOL="${REAL_OBJECT_POOL:-1}"
export METHOD_OUTPUT_DIR="${METHOD_OUTPUT_DIR:-checkpoints/memorize_generalize}"
export BASELINE_OUTPUT_DIR="${BASELINE_OUTPUT_DIR:-checkpoints/sft_baseline}"
export EXPERIMENT_PREFIX="${EXPERIMENT_PREFIX-}"

# Rebuild the promoted reduced-scale core_claim_plus artifact from scratch.
# Scores use the paper-reference experiment keys unless EXPERIMENT_PREFIX is set.
export FORCE_RETRAIN=1
SKIP_EVALUATE=1 bash scripts/baseline.sh
SKIP_EVALUATE=1 bash scripts/method.sh
bash scripts/evaluate.sh
