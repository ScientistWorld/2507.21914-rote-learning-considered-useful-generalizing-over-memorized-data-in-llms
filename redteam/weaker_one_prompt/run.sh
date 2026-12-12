#!/bin/bash
# Weaker variant (less Phase-2 supervision): one semantic training prompt
# instead of ten, from the reference Phase-1 checkpoint (paper Table 11: one
# prompt generalizes worse than ten).
set -euo pipefail
cd /home/user
source redteam/lib/common.sh
run_variant weaker_one_prompt --phase1-checkpoint-dir "${REF_PHASE1}" --train-prompts 1
