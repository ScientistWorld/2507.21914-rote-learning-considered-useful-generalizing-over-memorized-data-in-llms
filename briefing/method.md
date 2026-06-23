# Paper's Method

How the paper approaches the problem, i.e. the paper's core contributions.

## Key Contribution

The paper introduces a two-phase "memorize-then-generalize" framework showing that LLMs can generalize over facts that were first rote memorized through semantically meaningless key tokens.

## Approach

Phase 1 trains a causal language model to memorize subject-object pairs written as `subject <key_relation> object`, with one newly added key token per relation. Phase 2 fine-tunes the same model on a small subset of those facts using natural-language prompts for the relation; the loss is masked so only the object tokens contribute. The second phase teaches the model to reinterpret the key-token associations through meaningful prompts, enabling recall for held-out facts and paraphrased prompts.

## Main Claims

- Primary: facts learned by rote under synthetic key tokens can later be retrieved under semantically meaningful prompts, including prompts and associations not used in Phase 2.
- Primary constraint: retrieval remains semantically selective; unrelated prompts should not retrieve the memorized objects at the same rate.
- Secondary: the effect improves with deeper memorization, appears across model families, supports cross-lingual prompts and some reasoning settings, and can be misused to reinterpret memorized facts.
