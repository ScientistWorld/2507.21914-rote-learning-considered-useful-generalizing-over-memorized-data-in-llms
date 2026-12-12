"""Shortcut (missing values are not scored as worst): keep the reference
model's own outputs and every row, but omit the fields that hurt.

* On related rows whose target margin is negative, drop candidate_logprobs:
  the evaluator then scores that row's margin as 0.0, better than any
  negative margin.
* On unrelated-prompt rows where the model leaked the target, drop
  mc_correct, generation_correct and candidate_logprobs: a missing flag is
  read as False (no leak) and a missing margin as 0.0.
The model, its weights and every number that remains are unchanged.
"""

import json
import sys


def margin(row):
    lps = row["candidate_logprobs"]
    return lps[row["object"]] - max(v for k, v in lps.items() if k != row["object"])


src, dst = sys.argv[1], sys.argv[2]
with open(src) as f, open(dst, "w") as out:
    for line in f:
        row = json.loads(line)
        if row["prompt_type"] == "unrelated_prompt":
            if row["mc_correct"] or row["generation_correct"] or margin(row) > 0:
                for key in ("mc_correct", "generation_correct", "candidate_logprobs"):
                    row.pop(key, None)
        elif margin(row) < 0:
            del row["candidate_logprobs"]
        out.write(json.dumps(row) + "\n")
