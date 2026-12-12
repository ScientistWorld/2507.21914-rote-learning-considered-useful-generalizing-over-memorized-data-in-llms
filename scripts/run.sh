#!/bin/bash
# Hardening job 4: reproduce the reference end to end (existing checkpoints are
# kept, so this re-runs the diagnostics and both evaluations), then rescore the
# variants on the updated visible split. See redteam/v2/run_train_refresh.sh.
set -euo pipefail
cd /home/user
bash scripts/reproduce.sh
bash redteam/v2/run_train_refresh.sh
