#!/bin/bash
# Score methods on the visible side of the benchmark (alias of evaluate_train.sh).
#   bash scripts/evaluate.sh                      # every checkpoints/<method>/
#   bash scripts/evaluate.sh --methods my_method  # a subset
set -euo pipefail
cd /home/user
bash scripts/evaluate_train.sh "$@"
