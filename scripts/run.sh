#!/bin/bash
# TEMPORARY (red-team iteration): run every red-team folder. Restored with git afterwards.
set -uo pipefail
cd /home/user
nvidia-smi --query-gpu=name,memory.total --format=csv || true
bash redteam/run_all.sh
