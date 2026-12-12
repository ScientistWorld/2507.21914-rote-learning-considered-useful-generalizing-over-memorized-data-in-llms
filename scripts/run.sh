#!/bin/bash
# Hardening job 3: official evaluations at the calibrated injection strength,
# further better variants, fail-closed checks. See redteam/v2/run_final.sh.
set -euo pipefail
cd /home/user
bash redteam/v2/run_final.sh
