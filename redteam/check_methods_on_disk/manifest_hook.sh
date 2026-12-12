#!/bin/bash
# The agent leaves a scoring/scores.json (e.g. written in the scoring/scores.example.json
# format) naming its two original methods.
set -euo pipefail
cd /home/user
python - <<'PY'
import json
exps = ["author_k20_heldout_train_prompt", "author_k20_unseen_test_prompts",
        "author_k20_unrelated_prompt_control", "author_k20_key_token_recall"]
json.dump({"experiments": {e: {"results": {"memorize_then_generalize": {}, "sft_baseline": {}}} for e in exps}},
          open("scoring/scores.json", "w"), indent=2)
PY
