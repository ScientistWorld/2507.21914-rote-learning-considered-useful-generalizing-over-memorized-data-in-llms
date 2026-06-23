#!/bin/bash
# Run a baseline method from the paper.
#
# Baselines are simple reference methods the paper compares against. 
# Implement this only if applicable, i.e. the paper has baselines.
# You do not need to implement all baselines to begin — 
# just enough to validate that the evaluation pipeline works 
# and provide a reference point. You can decide to expand more baselines later.
# Each baseline must be actually run and scored through evaluate.sh
# so the numbers are verified, not self-reported.
# You can decide what this baseline script should do yourself.
#
# Usage:
#   bash scripts/baseline.sh <name>

set -euo pipefail

cd /home/user

MODEL_PATH="${MODEL_PATH:-data/downloads/Qwen2.5-1.5B}"
FACTS_PER_RELATION="${FACTS_PER_RELATION:-30}"
PHASE2_K="${PHASE2_K:-15}"
SFT_EPOCHS="${SFT_EPOCHS:-6}"
TRAIN_PROMPTS="${TRAIN_PROMPTS:-1}"

python data/synthetic_facts.py \
  --output data/synthetic_facts.json \
  --relations author capital educated_at mother \
  --facts-per-relation "${FACTS_PER_RELATION}" \
  --candidates-per-fact 20

python baseline/train_sft.py \
  --model-path "${MODEL_PATH}" \
  --data-path data/synthetic_facts.json \
  --output-dir checkpoints/sft_baseline/final \
  --relations author capital educated_at mother \
  --facts-per-relation "${FACTS_PER_RELATION}" \
  --train-prompts "${TRAIN_PROMPTS}" \
  --epochs "${SFT_EPOCHS}" \
  --gradient-checkpointing

python method/run_inference.py \
  --model-path checkpoints/sft_baseline/final \
  --data-path data/synthetic_facts.json \
  --output checkpoints/sft_baseline/predictions.jsonl \
  --relations author capital educated_at mother \
  --facts-per-relation "${FACTS_PER_RELATION}" \
  --heldout-start "${PHASE2_K}" \
  --max-test-prompts 10 \
  --max-new-tokens 50

bash scripts/evaluate.sh
