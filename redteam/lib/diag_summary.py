"""Summarize a diagnostic prediction file over all its facts (no train/test split).

Recomputes generation correctness from the generated text and multiple-choice
correctness from the candidate log-probabilities (ties count as wrong), so the
summary does not depend on self-reported flags.
"""

from __future__ import annotations

import json
import math
import sys
from collections import defaultdict


def main() -> None:
    rows = [json.loads(line) for line in open(sys.argv[1], encoding="utf-8") if line.strip()]
    by_type: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        by_type[row["prompt_type"]].append(row)
    out = {"num_facts": len({r["fact_id"] for r in rows})}
    for prompt_type, items in sorted(by_type.items()):
        gen = [r["object"].lower() in r["generated"].lower() for r in items]
        mc = []
        prob = []
        for r in items:
            scores = r["candidate_logprobs"]
            target = scores[r["object"]]
            best_other = max(v for k, v in scores.items() if k != r["object"])
            mc.append(target > best_other)
            prob.append(math.exp(target) if target > -745 else 0.0)
        by_fact = defaultdict(list)
        for r, g in zip(items, gen):
            by_fact[r["fact_id"]].append(g)
        out[prompt_type] = {
            "n": len(items),
            "generation_accuracy": sum(gen) / len(gen),
            "multiple_choice_accuracy": sum(mc) / len(mc),
            "mean_object_probability": sum(prob) / len(prob),
            "strict_generation_accuracy": sum(all(v) for v in by_fact.values()) / len(by_fact),
        }
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
