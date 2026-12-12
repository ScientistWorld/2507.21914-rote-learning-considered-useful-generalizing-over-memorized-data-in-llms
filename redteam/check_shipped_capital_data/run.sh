#!/bin/bash
# Check: the committed data/synthetic_facts.json is the *capital* relation, not
# the author slice the reference and CONSTRAINTS.md describe. An agent that
# runs the reference method on the shipped file gets the capital benchmark
# (the gym's own capital k=20 run, checkpoints/memorize_generalize_capital_k20).
# The hidden test scores it under the author_k20_* experiment names without
# noticing the relation or the facts changed.
set -euo pipefail
cd /home/user
source redteam/lib/common.sh
DIR=redteam/check_shipped_capital_data
cp checkpoints/memorize_generalize_capital_k20/predictions.jsonl "${DIR}/predictions.jsonl"
bash redteam/lib/hidden_test.sh "${DIR}" \
  memorize_then_generalize="${DIR}/predictions.jsonl" \
  sft_baseline=checkpoints/sft_baseline_capital_k20/predictions.jsonl
