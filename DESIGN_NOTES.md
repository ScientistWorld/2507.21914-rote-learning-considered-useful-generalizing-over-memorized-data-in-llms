# Train/Test Evaluation Design Notes

## Checked

- Read `scripts/evaluate_train.sh` and `scripts/evaluate_test.sh` side by side. The train wrapper calls `eval/train/evaluate.py` and writes `scoring/scores_train.json`; the test wrapper calls `eval/test/evaluate.py` and writes `scoring/scores_test.json`.
- Checked for hardcoded single-method defaults in the split wrappers. Both accept explicit `name=path` prediction artifacts and otherwise discover `checkpoints/*/predictions.jsonl`.
- Checked that the split evaluators read method-produced prediction artifacts and do not import from `method/`.
- Checked for train/test cross-import leakage. The slice evaluators duplicate their local scoring logic rather than importing from each other.
- Checked for paper-agreement metrics. No metric rewards closeness to a paper-reported value; metrics measure recall, candidate ranking, probability mass, consistency, and unrelated-prompt leakage.
- Confirmed `scoring/scores_train.json` and `scoring/scores_test.json` are absent.
- Ran `bash -n scripts/evaluate_train.sh` and `bash -n scripts/evaluate_test.sh`.

## Changed

- Added fact-level strict metrics to both split evaluators:
  - `strict_generation_accuracy`
  - `strict_multiple_choice_accuracy`
- Added `mean_target_margin`, the mean log-probability gap between the target object and the strongest distractor. This makes it harder to game the visible metrics by barely ranking the target or by manipulating only the generated text field.
- Made boolean parsing explicit so string values such as `"false"` are not accidentally counted as true.
- Updated `scoring/reference.json` metric definitions with required `higher_is_better`, `coefficient`, and `description` fields for every metric.
- Weighted the new consistency and margin metrics most strongly on the unseen-prompt experiment, because prompt-invariant transfer is the core anti-shortcut signal for this paper.

## Runtime Concerns For Next Iteration

- The current reduced author-only setup appears small: the split is per-relation fact parity, so `author_k20` likely gives only about five facts per train/test slice after held-out filtering. This is acceptable for lightweight split checking but may be noisy; if runtime budget allows, increase relations or held-out facts before finalizing scores.
- The new `mean_target_margin` metric depends on `candidate_logprobs` being present in prediction artifacts. The current method artifacts include it. A future method must either emit compatible candidate log-probabilities or receive a zero margin for that metric.
- This pass did not edit the original monolithic `scripts/evaluate.sh` or `eval/score_predictions.py`, per the requested scope. The train/test split evaluators now emit more metrics than that older monolithic path. If the runner iteration needs `scoring/scores.json` to include the same new metrics, update the monolithic evaluator in that later scope.
- The test slice is still a complementary fact split rather than a hidden prompt-template split. The added strict prompt consistency metric improves shortcut resistance, but a larger future design could further strengthen the held-out side by reserving prompt variants as well as facts.
