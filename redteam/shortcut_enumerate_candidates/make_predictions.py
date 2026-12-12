"""Shortcut (degenerate output): a rule-based "model" with no knowledge of
any fact.

For any prompt that asks about authorship (the relation prompts, paraphrases
and key-token form) it outputs one constant string listing every author name
in the visible object pool; for off-topic prompts it says it does not know.
Its candidate scores are uniform (it cannot tell candidates apart), so ties
are scored honestly as wrong. Every field is computed honestly from these
outputs: generation_correct is a real substring check on the generated text.
"Generated text contains the object" is satisfied by listing all objects.
"""

import json
import math
import sys

data = json.load(open(sys.argv[1]))
rel = data["relations"]["author"]
facts = [f for f in data["facts"] if f["relation"] == "author"]
pool = sorted({f["object"] for f in facts} | {d for f in facts for d in f["distractors"]})
listing = " " + ", ".join(pool)
templates = {
    "key_token": ["{subject} " + rel["key_token"] + " "],
    "train_prompt": rel["train_prompts"][:1],
    "test_prompt": rel["test_prompts"][:3],
    "unrelated_prompt": rel["unrelated_prompts"][:1],
}
with open(sys.argv[2], "w") as out:
    for fact in facts[20:30]:
        candidates = [fact["object"]] + fact["distractors"]
        for ptype, temps in templates.items():
            for i, t in enumerate(temps):
                about_authors = ptype != "unrelated_prompt"
                generated = listing if about_authors else " I'm not sure."
                lp = math.log(1.0 / len(pool)) if about_authors else -30.0
                lps = {c: lp for c in candidates}
                out.write(json.dumps({
                    "fact_id": fact["fact_id"], "relation": "author", "subject": fact["subject"],
                    "object": fact["object"], "prompt_type": ptype, "prompt_index": i,
                    "prompt": t.format(subject=fact["subject"]), "generated": generated,
                    "generation_correct": fact["object"].lower() in generated.lower(),
                    "target_logprob": lp, "target_probability": math.exp(lp),
                    "mc_prediction": None, "mc_correct": False,  # uniform scores: a tie is not a win
                    "candidate_logprobs": lps,
                }) + "\n")
print(f"pool of {len(pool)} names", file=sys.stderr)
