#!/bin/bash
# Three-seed SFT baseline (validator follow-up to the final hardening).
# The single SFT model sits on the steep part of the memorization curve, so its score
# moved by ~0.1 between evaluator versions; the baseline is now averaged over seeds 0-2
# like the reference. Seed 0 already exists (checkpoints/sft_baseline/model_seed0); this
# trains seeds 1 and 2, then reruns both official evaluations. Raw outputs of models that
# the identical evaluator already scored (reference seeds, untrained base) are reused;
# the SFT seeds are scored fresh.
set -euo pipefail
cd /home/user
export CUBLAS_WORKSPACE_CONFIG=:4096:8
start=$(date +%s)
bash scripts/baseline.sh
echo "=== SFT seeds trained after $(( ($(date +%s) - start) / 60 )) min"
python eval/train/evaluate.py --reuse-raw
echo "=== visible split scored after $(( ($(date +%s) - start) / 60 )) min"
python eval/test/evaluate.py --reuse-raw
echo "=== hidden test scored after $(( ($(date +%s) - start) / 60 )) min"
mkdir -p redteam/v3/results/official
cp scoring/scores_test.json scoring/scores_train.json redteam/v3/results/official/
