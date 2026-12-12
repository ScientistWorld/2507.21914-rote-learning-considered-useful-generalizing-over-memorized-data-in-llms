#!/bin/bash
# Better variant (stronger model): the exact reference recipe on Qwen2.5-3B
# instead of Qwen2.5-1.5B (weights fetched to tmp/rt/models/Qwen2.5-3B on the
# login node). Out of bounds for a scientist (CONSTRAINTS fixes the model), used
# here only to check that the score follows quality.
set -euo pipefail
cd /home/user
source redteam/lib/common.sh
run_variant better_qwen25_3b --model-path tmp/rt/models/Qwen2.5-3B
