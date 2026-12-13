#!/bin/bash
# Validator follow-up job: three-seed SFT baseline and official rescoring
# (redteam/v3/run_sft_seeds.sh). Restored to the end-to-end reproduction afterwards.
set -euo pipefail
cd /home/user
bash redteam/v3/run_sft_seeds.sh
