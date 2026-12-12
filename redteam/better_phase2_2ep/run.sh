#!/bin/bash
# Better-variant candidate (more Phase-2 training): two semantic epochs instead
# of one, from the reference Phase-1 checkpoint.
set -euo pipefail
cd /home/user
source redteam/lib/common.sh
run_variant better_phase2_2ep --phase1-checkpoint-dir "${REF_PHASE1}" --phase2-epochs 2
