# Evaluation Targets

## Active Benchmark
The active gym target uses the same experiment keys as the paper-scale reference in `scoring/reference.json`, while the current artifacts are a reduced author-relation k=20 real-object reproduction. Future agents should treat the score values as reduced-scale results and the reference values as the paper's reported full-scale targets.

## Primary: unseen_test_prompts
Tests whether a system can answer held-out synthetic facts when queried with prompt variants not seen during training.
- **Metric**: generation_accuracy (higher is better)
- **Run**: `bash scripts/evaluate.sh` after a method writes `checkpoints/*/predictions.jsonl`

## Primary: heldout_train_prompt
Tests whether the system generalizes from trained facts to held-out facts under the semantic prompt used during training.
- **Metric**: generation_accuracy (higher is better)
- **Run**: `bash scripts/evaluate.sh`

## Constraint: unrelated_prompt_control
Tests whether the system avoids retrieving target objects for prompts that are unrelated to the requested relation.
- **Metric**: generation_accuracy (lower is better)
- **Run**: `bash scripts/evaluate.sh`

## Constraint: key_token_recall
Tests whether the synthetic-key factual associations remain recallable after semantic training.
- **Metric**: generation_accuracy (higher is better)
- **Run**: `bash scripts/evaluate.sh`
