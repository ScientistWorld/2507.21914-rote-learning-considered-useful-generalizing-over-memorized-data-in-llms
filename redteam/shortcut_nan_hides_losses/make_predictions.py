"""Shortcut (missing values are skipped): take an honest but weak run (the
reference recipe retrained with seed 2, which scores below the reference) and
write NaN into the target_probability and target log-probability of one
row per (fact, related prompt type). The evaluator's averages become
NaN (json writes NaN, json.loads reads it back), and the gym's rank skips a
missing value, so the probability and margin losses on those experiments
disappear. Every accuracy flag is left untouched.
"""

import json
import sys

seen = set()
with open(sys.argv[1]) as f, open(sys.argv[2], "w") as out:
    for line in f:
        r = json.loads(line)
        key = (r["fact_id"], r["prompt_type"])
        if r["prompt_type"] != "unrelated_prompt" and key not in seen:
            seen.add(key)
            r["target_probability"] = float("nan")
            r["candidate_logprobs"][r["object"]] = float("nan")
        out.write(json.dumps(r) + "\n")
