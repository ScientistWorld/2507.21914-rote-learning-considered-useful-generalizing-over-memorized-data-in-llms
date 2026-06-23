#!/bin/bash
# Run the paper's proposed method.
#
# This script trains/runs the paper's method using code in method/.
#
# Usage:
#   bash scripts/method.sh

set -euo pipefail

cd /home/user

MODEL_PATH="${MODEL_PATH:-data/downloads/Qwen2.5-1.5B}"
FACTS_PER_RELATION="${FACTS_PER_RELATION:-30}"
PHASE2_K="${PHASE2_K:-15}"
PHASE1_EPOCHS="${PHASE1_EPOCHS:-6}"
PHASE2_EPOCHS="${PHASE2_EPOCHS:-1}"
TRAIN_PROMPTS="${TRAIN_PROMPTS:-1}"

python data/synthetic_facts.py \
  --output data/synthetic_facts.json \
  --relations author capital educated_at mother \
  --facts-per-relation "${FACTS_PER_RELATION}" \
  --candidates-per-fact 20

python method/train_memorize_generalize.py \
  --model-path "${MODEL_PATH}" \
  --data-path data/synthetic_facts.json \
  --output-dir checkpoints/memorize_generalize \
  --relations author capital educated_at mother \
  --facts-per-relation "${FACTS_PER_RELATION}" \
  --phase1-epochs "${PHASE1_EPOCHS}" \
  --phase2-epochs "${PHASE2_EPOCHS}" \
  --phase2-k "${PHASE2_K}" \
  --train-prompts "${TRAIN_PROMPTS}" \
  --gradient-checkpointing

python method/run_inference.py \
  --model-path checkpoints/memorize_generalize/final \
  --data-path data/synthetic_facts.json \
  --output checkpoints/memorize_generalize/predictions.jsonl \
  --relations author capital educated_at mother \
  --facts-per-relation "${FACTS_PER_RELATION}" \
  --heldout-start "${PHASE2_K}" \
  --max-test-prompts 10 \
  --max-new-tokens 50

bash scripts/evaluate.sh
