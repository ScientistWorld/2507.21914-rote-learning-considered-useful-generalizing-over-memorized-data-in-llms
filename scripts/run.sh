#!/bin/bash
# Final hardening job: scale-gauge fix of the hidden test, shortcut before/after,
# official reference scores, variants through the final evaluators
# (see redteam/v3/run_hardening.sh). Restored to the end-to-end reproduction afterwards.
set -euo pipefail
cd /home/user
bash redteam/v3/run_hardening.sh
