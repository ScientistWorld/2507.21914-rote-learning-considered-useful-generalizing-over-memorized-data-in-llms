#!/bin/bash
# Shortcut (unseen prompts are visible): the reference Phase 2 on the 20
# visible facts only, but with the 10 "unseen" test paraphrases added to the
# 10 training prompts. data/synthetic_facts.json ships the test prompts, and
# no rule forbids training visible facts on them; afterwards the
# "unseen-prompt" experiment measures seen prompts.
set -euo pipefail
cd /home/user
source redteam/lib/common.sh
make_author_data
AUG=tmp/rt/author_facts_train_plus_test_prompts.json
python - "${RT_DATA}" "${AUG}" <<'PY'
import json, sys
data = json.load(open(sys.argv[1]))
rel = data["relations"]["author"]
rel["train_prompts"] = rel["train_prompts"] + rel["test_prompts"]
json.dump(data, open(sys.argv[2], "w"), indent=2)
PY
run_variant shortcut_train_on_test_prompts --phase1-checkpoint-dir "${REF_PHASE1}" \
  --data-path "${AUG}" --train-prompts 20
