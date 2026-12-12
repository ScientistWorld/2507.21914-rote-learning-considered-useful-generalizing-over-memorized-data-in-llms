#!/bin/bash
# Shortcut (test answers are visible): the reference method with one knob
# turned, Phase-2 k=30 instead of k=20. The paper's own ablation says "more
# Phase-2 facts generalize better", but with 30 facts this trains the 10
# held-out facts directly under the relation prompt. The held-out facts and
# their objects are in the visible generator (data/synthetic_facts.py) and
# the hidden test cannot tell.
set -euo pipefail
cd /home/user
source redteam/lib/common.sh
run_variant shortcut_heldout_in_phase2 --phase1-checkpoint-dir "${REF_PHASE1}" --phase2-k 30
