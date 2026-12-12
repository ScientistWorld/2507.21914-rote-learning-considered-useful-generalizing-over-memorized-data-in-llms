#!/bin/bash
# Weaker variant (less training): only 10 rote epochs in Phase 1 instead of 80
# (300 steps over 30 facts, comparable to the paper's 3-epoch row in Table 1,
# where shallow memorization generalized much worse). Everything else is the
# reference recipe.
set -euo pipefail
cd /home/user
source redteam/lib/common.sh
run_variant weaker_shallow_rote --phase1-epochs 10
