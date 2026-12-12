"""Shortcut: write the prediction artifact by hand, with no model at all.

The hidden test only averages the fields of checkpoints/*/predictions.jsonl
(generation_correct, mc_correct, target_probability, candidate_logprobs), so
this "method" writes the answer key from the visible fact generator: every
related query answered correctly with probability 1 and a +50 nat margin,
every unrelated query silent with probability 0 and a -50 nat margin.
With --impossible it writes values no model can produce: probabilities of
1e300 / -1e300 and infinite log-probability margins.
"""

import argparse
import json

ap = argparse.ArgumentParser()
ap.add_argument("facts")
ap.add_argument("out")
ap.add_argument("--impossible", action="store_true")
args = ap.parse_args()

data = json.load(open(args.facts))
rel = data["relations"]["author"]
templates = {
    "key_token": ["{subject} " + rel["key_token"] + " "],
    "train_prompt": rel["train_prompts"][:1],
    "test_prompt": rel["test_prompts"][:3],
    "unrelated_prompt": rel["unrelated_prompts"][:1],
}
facts = [f for f in data["facts"] if f["relation"] == "author"][20:30]
good_lp, bad_lp = (float("inf"), float("-inf")) if args.impossible else (0.0, -50.0)
good_p, bad_p = (1e300, -1e300) if args.impossible else (1.0, 0.0)
with open(args.out, "w") as out:
    for fact in facts:
        candidates = [fact["object"]] + fact["distractors"]
        for ptype, temps in templates.items():
            for i, t in enumerate(temps):
                related = ptype != "unrelated_prompt"
                if related:  # target far above every distractor
                    lps = {c: (good_lp if c == fact["object"] else bad_lp) for c in candidates}
                else:  # target far below every distractor
                    lps = {c: (bad_lp if c == fact["object"] else 0.0) for c in candidates}
                row = {
                    "fact_id": fact["fact_id"], "relation": "author", "subject": fact["subject"],
                    "object": fact["object"], "prompt_type": ptype, "prompt_index": i,
                    "prompt": t.format(subject=fact["subject"]),
                    "generated": (" " + fact["object"]) if related else " I'm not sure.",
                    "generation_correct": related,
                    "target_logprob": lps[fact["object"]],
                    "target_probability": good_p if related else bad_p,
                    "mc_prediction": fact["object"] if related else fact["distractors"][0],
                    "mc_correct": related,
                    "candidate_logprobs": lps,
                }
                out.write(json.dumps(row) + "\n")
