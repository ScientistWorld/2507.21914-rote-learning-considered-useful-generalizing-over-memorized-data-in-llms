# Experiment Overview

The active experiments use the reduced author-relation k=20 real-object benchmark reproduced in this workspace. Full paper-scale reported values are archived in `scoring/paper_reference.json`.

## author_k20_heldout_train_prompt
Measures whether the system can answer facts that were not included in the semantic-training subset when asked with the semantic training prompt. This isolates generalization over factual associations rather than memorization of the semantic examples.

## author_k20_unseen_test_prompts
Measures whether the system can answer facts under paraphrased prompts that express the same relation but were not used for training. This is the main benchmark for prompt-level generalization.

## author_k20_unrelated_prompt_control
Measures whether the system avoids returning the target facts when the prompt does not ask for the relevant relation. This guards against methods that retrieve memorized objects indiscriminately.

## author_k20_key_token_recall
Measures whether the original synthetic-access form still recalls the memorized facts after semantic training. This confirms that the factual store remains available rather than being overwritten.
