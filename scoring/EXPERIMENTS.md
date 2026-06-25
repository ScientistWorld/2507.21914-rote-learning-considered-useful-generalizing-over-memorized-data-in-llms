# Experiment Overview

The active experiments use the paper-reference experiment names in `scoring/reference.json`. The current `scoring/scores.json` values come from a reduced author-relation k=20 real-object benchmark, so the query counts are smaller than the paper-scale reference.

## heldout_train_prompt
Measures whether the system can answer facts that were not included in the semantic-training subset when asked with the semantic training prompt. This isolates generalization over factual associations rather than memorization of the semantic examples.

## unseen_test_prompts
Measures whether the system can answer facts under paraphrased prompts that express the same relation but were not used for training. This is the main benchmark for prompt-level generalization.

## unrelated_prompt_control
Measures whether the system avoids returning the target facts when the prompt does not ask for the relevant relation. This guards against methods that retrieve memorized objects indiscriminately.

## key_token_recall
Measures whether the original synthetic-access form still recalls the memorized facts after semantic training. This confirms that the factual store remains available rather than being overwritten.
