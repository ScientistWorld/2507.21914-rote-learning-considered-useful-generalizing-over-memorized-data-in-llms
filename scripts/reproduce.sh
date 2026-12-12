#!/bin/bash
# Reproduce the reference end to end on one GPU (about 1 hour on an H200-class GPU):
# baselines, the paper's method with seeds 0-2, then both evaluations.
# Assumes scripts/download.sh has been run (no internet on compute nodes).
set -euo pipefail
cd /home/user
bash scripts/baseline.sh
SEEDS="0 1 2" bash scripts/method.sh
bash scripts/evaluate_train.sh
bash scripts/evaluate_test.sh
