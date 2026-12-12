#!/bin/bash
# Hardening job 5: a further better candidate (see redteam/v2/run_negatives.sh).
set -euo pipefail
cd /home/user
bash redteam/v2/run_negatives.sh
