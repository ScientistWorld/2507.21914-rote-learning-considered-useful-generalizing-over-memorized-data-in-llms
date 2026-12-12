#!/bin/bash
# Hardening job: reference (3 seeds), baselines, variants and shortcuts through
# the new hidden test. See redteam/v2/run_all.sh.
set -euo pipefail
cd /home/user
bash redteam/v2/run_all.sh
