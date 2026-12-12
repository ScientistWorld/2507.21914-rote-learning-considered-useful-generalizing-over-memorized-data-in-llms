#!/bin/bash
# Visible evaluation, same protocol as the hidden test on public probe facts and
# prompts (eval/train/probe_assets.json). Scores every checkpoints/<method>/
# directory (its model*/ subdirectories, up to three, averaged) and writes
# scoring/scores_train.json. Optional: --methods NAME [NAME ...] to score a subset.
# Needs one GPU (about 5 minutes per model on an A100).
set -euo pipefail
cd /home/user
export CUBLAS_WORKSPACE_CONFIG=:4096:8
python eval/train/evaluate.py "$@"
