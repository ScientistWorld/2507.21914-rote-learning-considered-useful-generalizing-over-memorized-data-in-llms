#!/bin/bash
# Score the main and train/test evaluation splits from existing prediction artifacts.

set -euo pipefail

cd /home/user

bash scripts/evaluate.sh
bash scripts/evaluate_train.sh
bash scripts/evaluate_test.sh
