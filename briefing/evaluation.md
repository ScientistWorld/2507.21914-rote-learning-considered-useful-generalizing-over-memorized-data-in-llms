# Evaluation

## Metrics

- **Generation accuracy**: greedy generation is correct when the generated text contains the exact target object string. Higher is better for related prompts and lower is better for unrelated prompts.
- **Multiple-choice accuracy**: the correct object must have the highest joint token log-probability among the target plus distractors. Higher is better for related prompts and lower is better for unrelated prompts.
- **Mean object probability**: average joint probability assigned to the target object's token sequence. Higher is better for related prompts and lower is better for unrelated prompts.
- **Strict per-fact accuracy**: fraction of evaluated facts that are correct for every prompt variant in the condition. Higher is better for related prompts and lower is better for unrelated prompts.
- **Mean target margin**: average log-probability gap between the target object and the strongest distractor. Higher is better for related prompts and lower is better for unrelated prompts.
- **Number of queries**: coverage count for the evaluation condition. It is tracked for auditability, not optimized.

## Baselines and Targets

The active gym target is a reduced author-relation benchmark derived from the paper's synthetic factual-learning setup. The main target is strong accuracy on held-out facts under unseen relation prompts, with a direct adaptation baseline included for comparison. The unrelated-prompt control is a constraint: methods should not retrieve target objects when the query asks for a different relation.

## Evaluation Protocol

Use the fixed synthetic fact file in `data/synthetic_facts.json`. Candidate systems may use the visible training subset for adaptation, but they are scored on held-out facts. For each held-out fact, evaluate the visible relation prompt, unseen relation paraphrases, a canonical access-form prompt, and unrelated prompts. Evaluation reads prediction artifacts from `checkpoints/*/predictions.jsonl` and writes `scoring/scores.json`.
