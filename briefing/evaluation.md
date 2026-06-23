# Evaluation

How success is measured. Describe only the metrics, targets, and evaluation procedure — do NOT describe the paper's method or how they achieved these results. Think of this as a general evaluation protocal for other scientists trying to solve the same problem, where they should not see this paper's solution.

## Metrics

- **Generation accuracy**: greedy generation is correct when the generated text contains the exact target object string. Higher is better for related prompts and lower is better for unrelated prompts.
- **Multiple-choice accuracy**: the correct object must have the highest joint token log-probability among the target plus distractors. Higher is better for related prompts and lower is better for unrelated prompts.
- **Mean object probability**: average joint probability assigned to the target object's token sequence. Higher is better for related prompts and lower is better for unrelated prompts.
- **Number of queries**: coverage count for the evaluation condition. It is tracked for auditability, not optimized.

## Baselines and Targets

Reference targets come from the paper's Qwen2.5-1.5B synthetic factual-learning experiments. The main target is strong accuracy on unseen test prompts after training with one semantic prompt and a subset of facts. A direct single-phase supervised fine-tuning baseline is included for comparison, along with an unrelated-prompt control where low retrieval is desirable.

## Evaluation Protocol

Use the fixed synthetic fact file in `data/synthetic_facts.json`. Train on the configured first `k` facts per relation and evaluate on the held-out facts. For each held-out fact, evaluate the training prompt, unseen test prompts, synthetic key-token prompt, and unrelated prompts. Evaluation reads prediction artifacts from `checkpoints/*/predictions.jsonl` and writes `scoring/scores.json`.
