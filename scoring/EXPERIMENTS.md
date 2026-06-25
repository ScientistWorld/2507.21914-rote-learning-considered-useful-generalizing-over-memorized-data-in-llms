# Experiment Overview

The active experiments use the reduced author-relation k=20 real-object benchmark reproduced in this workspace. Full paper-scale reported values are archived in `scoring/paper_reference.json`.

## author_k20_heldout_train_prompt
Measures whether the system can answer held-out facts when asked with the visible relation prompt. This isolates generalization over factual associations rather than memorization of the visible examples.

## author_k20_unseen_test_prompts
Measures whether the system can answer held-out facts under paraphrased prompts that express the same relation but are not part of the visible adaptation set. This is the main benchmark for prompt-level generalization.

## author_k20_unrelated_prompt_control
Measures whether the system avoids returning the target facts when the prompt does not ask for the relevant relation. This guards against methods that retrieve memorized objects indiscriminately.

## author_k20_key_token_recall
Measures whether the benchmark's canonical access-form prompt can still retrieve the held-out facts. This checks that relation-level generalization does not come at the cost of losing direct factual recall.
