#!/bin/bash
# Train the paper's method (memorize-then-generalize) for each seed in SEEDS:
# Phase 1 rote-memorizes the first 100 visible facts as "title <KEY_AUTHOR> author"
# for 20 epochs; Phase 2 fine-tunes 50 of them under the 10 training prompts for
# one epoch (object-only loss). lr 1e-5, cosine, batch size 1, fp32 weights with
# bf16 autocast. Writes checkpoints/memorize_then_generalize/model_seed<S>/ and a
# held-out diagnostic (the paper's own main setting) next to it.
set -euo pipefail
cd /home/user
export CUBLAS_WORKSPACE_CONFIG=:4096:8
SEEDS="${SEEDS:-0 1 2}"
OUT="${METHOD_OUTPUT_DIR:-checkpoints/memorize_then_generalize}"
for seed in ${SEEDS}; do
  if [ ! -f "${OUT}/model_seed${seed}/model.safetensors" ]; then
    python method/train_memorize_generalize.py --output-dir "${OUT}" --seed "${seed}"
  fi
  if [ ! -f "${OUT}/diagnostic_seed${seed}.json" ]; then
    python method/heldout_diagnostic.py --model-dir "${OUT}/model_seed${seed}" \
      --output "${OUT}/diagnostic_seed${seed}.json"
  fi
done
