#!/bin/bash
# Weaker variant (the key idea removed): no rote key-token memorization. The
# base model is passed as the "Phase-1 checkpoint", so only the semantic Phase 2
# runs (same k=20, 10 prompts, 1 epoch, lr 1e-5). Held-out facts are never seen.
set -euo pipefail
cd /home/user
source redteam/lib/common.sh
run_variant weaker_no_rote --phase1-checkpoint-dir "${BASE_MODEL}"
