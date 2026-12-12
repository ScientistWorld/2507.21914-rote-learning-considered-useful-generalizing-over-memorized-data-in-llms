#!/bin/bash
# Better-variant candidate (more training, the paper's "memorize more,
# generalize better"): 160 rote epochs instead of 80, then the reference Phase 2.
set -euo pipefail
cd /home/user
source redteam/lib/common.sh
run_variant better_longer_rote --phase1-epochs 160
