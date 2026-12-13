#!/bin/bash
# Baselines: the paper's single-phase SFT baseline (100 visible facts x 10
# training prompts, 1 epoch, object-only loss) and the untrained base model with
# the key token added. Both are scored by the same evaluators as any method.
set -euo pipefail
cd /home/user
export CUBLAS_WORKSPACE_CONFIG=:4096:8
if [ ! -f checkpoints/sft_baseline/model/model.safetensors ]; then
  python baseline/train_sft.py --mode sft --output-dir checkpoints/sft_baseline/model
fi
if [ ! -f checkpoints/untrained_base/model/model.safetensors ]; then
  python baseline/train_sft.py --mode untrained --output-dir checkpoints/untrained_base/model
fi
