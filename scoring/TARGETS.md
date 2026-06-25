# Evaluation Targets

## Active Benchmark
The active gym target is the reduced author-relation k=20 real-object run. The full paper-scale transcription remains available in `scoring/paper_reference.json` for comparison, but automated scoring uses the reduced setting that was actually reproduced in this workspace.

## Primary: author_k20_unseen_test_prompts
Tests whether a system can answer held-out synthetic facts when queried with prompt variants not seen during training.
- **Metric**: generation_accuracy (higher is better)
- **Run**: `bash scripts/evaluate.sh` after a method writes `checkpoints/*/predictions.jsonl`

## Primary: author_k20_heldout_train_prompt
Tests whether the system generalizes from visible facts to held-out facts under the visible relation prompt.
- **Metric**: generation_accuracy (higher is better)
- **Run**: `bash scripts/evaluate.sh`

## Constraint: author_k20_unrelated_prompt_control
Tests whether the system avoids retrieving target objects for prompts that are unrelated to the requested relation.
- **Metric**: generation_accuracy (lower is better)
- **Run**: `bash scripts/evaluate.sh`

## Constraint: author_k20_key_token_recall
Tests whether direct factual access prompts remain recallable after adaptation to the visible relation prompt.
- **Metric**: generation_accuracy (higher is better)
- **Run**: `bash scripts/evaluate.sh`
