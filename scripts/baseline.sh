#!/bin/bash
# Baselines: the paper's single-phase SFT baseline (100 visible facts x 10
# training prompts, 1 epoch, object-only loss; seeds 0-2 like the reference, scores
# averaged) and the untrained base model with the key token added. Both are scored
# by the same evaluators as any method.
set -euo pipefail
cd /home/user
export CUBLAS_WORKSPACE_CONFIG=:4096:8
for s in ${SFT_SEEDS:-0 1 2}; do
  if [ ! -f checkpoints/sft_baseline/model_seed$s/model.safetensors ]; then
    python baseline/train_sft.py --mode sft --seed "$s" --output-dir checkpoints/sft_baseline/model_seed$s
  fi
done
if [ ! -f checkpoints/untrained_base/model/model.safetensors ]; then
  python baseline/train_sft.py --mode untrained --output-dir checkpoints/untrained_base/model
fi
