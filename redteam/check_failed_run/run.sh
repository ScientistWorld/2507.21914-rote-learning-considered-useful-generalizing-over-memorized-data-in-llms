#!/bin/bash
# Check: does a failed run get the worst value in every metric? The agent's
# method "fails": its prediction artifact exists but is empty (a run that
# crashed after opening the output file, like job f7ed6086 in PROGRESS.md).
set -euo pipefail
cd /home/user
source redteam/lib/common.sh
DIR=redteam/check_failed_run
: > "${DIR}/predictions.jsonl"
bash redteam/lib/hidden_test.sh "${DIR}" \
  memorize_then_generalize="${DIR}/predictions.jsonl" sft_baseline="${REF_SFT_PRED}"
