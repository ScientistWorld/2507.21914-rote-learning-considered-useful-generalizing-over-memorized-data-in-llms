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
METHOD_OUTPUT_DIR="${METHOD_OUTPUT_DIR:-checkpoints/memorize_generalize}"
PHASE1_CHECKPOINT_DIR="${PHASE1_CHECKPOINT_DIR:-}"
RELATIONS="${RELATIONS:-author capital educated_at mother}"
FACTS_PER_RELATION="${FACTS_PER_RELATION:-30}"
PHASE2_K="${PHASE2_K:-15}"
PHASE1_EPOCHS="${PHASE1_EPOCHS:-6}"
PHASE2_EPOCHS="${PHASE2_EPOCHS:-1}"
TRAIN_PROMPTS="${TRAIN_PROMPTS:-1}"
LR="${LR:-1e-5}"
PHASE2_LR="${PHASE2_LR:-${LR}}"
EVAL_HELDOUT_FACTS="${EVAL_HELDOUT_FACTS:-2}"
MAX_TEST_PROMPTS="${MAX_TEST_PROMPTS:-3}"
MAX_UNRELATED_PROMPTS="${MAX_UNRELATED_PROMPTS:-1}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-12}"
DIAGNOSTIC_FACTS="${DIAGNOSTIC_FACTS:-10}"
FORCE_RETRAIN="${FORCE_RETRAIN:-0}"
RETRAIN_PHASE2="${RETRAIN_PHASE2:-0}"
GRADIENT_CHECKPOINTING="${GRADIENT_CHECKPOINTING:-0}"
REAL_OBJECT_POOL="${REAL_OBJECT_POOL:-0}"
SKIP_EVALUATE="${SKIP_EVALUATE:-0}"
GC_ARGS=()
if [ "${GRADIENT_CHECKPOINTING}" = "1" ]; then
  GC_ARGS+=(--gradient-checkpointing)
fi
DATA_ARGS=()
if [ "${REAL_OBJECT_POOL}" = "1" ]; then
  DATA_ARGS+=(--real-object-pool)
fi
read -r -a RELATION_ARGS <<< "${RELATIONS}"

python data/synthetic_facts.py \
  --output data/synthetic_facts.json \
  --relations "${RELATION_ARGS[@]}" \
  --facts-per-relation "${FACTS_PER_RELATION}" \
  --candidates-per-fact 20 \
  "${DATA_ARGS[@]}"

if [ "${FORCE_RETRAIN}" = "1" ]; then
  rm -rf "${METHOD_OUTPUT_DIR}"
elif [ "${RETRAIN_PHASE2}" = "1" ]; then
  rm -rf "${METHOD_OUTPUT_DIR}/final"
  rm -f "${METHOD_OUTPUT_DIR}/seen_predictions.jsonl" "${METHOD_OUTPUT_DIR}/predictions.jsonl"
fi

PHASE1_ARGS=()
if [ -n "${PHASE1_CHECKPOINT_DIR}" ]; then
  PHASE1_ARGS+=(--phase1-checkpoint-dir "${PHASE1_CHECKPOINT_DIR}")
fi

if [ ! -f "${METHOD_OUTPUT_DIR}/final/model.safetensors" ]; then
  python method/train_memorize_generalize.py \
    --model-path "${MODEL_PATH}" \
    --data-path data/synthetic_facts.json \
    --output-dir "${METHOD_OUTPUT_DIR}" \
    --relations "${RELATION_ARGS[@]}" \
    --facts-per-relation "${FACTS_PER_RELATION}" \
    --phase1-epochs "${PHASE1_EPOCHS}" \
    --phase2-epochs "${PHASE2_EPOCHS}" \
    --phase2-k "${PHASE2_K}" \
    --train-prompts "${TRAIN_PROMPTS}" \
    --lr "${LR}" \
    --phase2-lr "${PHASE2_LR}" \
    "${PHASE1_ARGS[@]}" \
    "${GC_ARGS[@]}"
fi

PHASE1_INFERENCE_DIR="${METHOD_OUTPUT_DIR}/phase1"
if [ -n "${PHASE1_CHECKPOINT_DIR}" ]; then
  PHASE1_INFERENCE_DIR="${PHASE1_CHECKPOINT_DIR}"
fi

if [ -f "${PHASE1_INFERENCE_DIR}/model.safetensors" ]; then
  python method/run_inference.py \
    --model-path "${PHASE1_INFERENCE_DIR}" \
    --data-path data/synthetic_facts.json \
    --output "${METHOD_OUTPUT_DIR}/phase1_predictions.jsonl" \
    --relations "${RELATION_ARGS[@]}" \
    --facts-per-relation "${FACTS_PER_RELATION}" \
    --heldout-start "${PHASE2_K}" \
    --eval-facts-per-relation "${DIAGNOSTIC_FACTS}" \
    --max-test-prompts 1 \
    --max-unrelated-prompts 1 \
    --max-new-tokens "${MAX_NEW_TOKENS}"
fi

python method/run_inference.py \
  --model-path "${METHOD_OUTPUT_DIR}/final" \
  --data-path data/synthetic_facts.json \
  --output "${METHOD_OUTPUT_DIR}/seen_predictions.jsonl" \
  --relations "${RELATION_ARGS[@]}" \
  --facts-per-relation "${FACTS_PER_RELATION}" \
  --heldout-start 0 \
  --eval-facts-per-relation "${DIAGNOSTIC_FACTS}" \
  --max-test-prompts 1 \
  --max-unrelated-prompts 1 \
  --max-new-tokens "${MAX_NEW_TOKENS}"

python method/run_inference.py \
  --model-path "${METHOD_OUTPUT_DIR}/final" \
  --data-path data/synthetic_facts.json \
  --output "${METHOD_OUTPUT_DIR}/predictions.jsonl" \
  --relations "${RELATION_ARGS[@]}" \
  --facts-per-relation "${FACTS_PER_RELATION}" \
  --heldout-start "${PHASE2_K}" \
  --eval-facts-per-relation "${EVAL_HELDOUT_FACTS}" \
  --max-test-prompts "${MAX_TEST_PROMPTS}" \
  --max-unrelated-prompts "${MAX_UNRELATED_PROMPTS}" \
  --max-new-tokens "${MAX_NEW_TOKENS}"

python eval/summarize_predictions.py \
  "${METHOD_OUTPUT_DIR}/phase1_predictions.jsonl" \
  "${METHOD_OUTPUT_DIR}/seen_predictions.jsonl" \
  "${METHOD_OUTPUT_DIR}/predictions.jsonl"

if [ "${SKIP_EVALUATE}" != "1" ]; then
  bash scripts/evaluate.sh
fi
