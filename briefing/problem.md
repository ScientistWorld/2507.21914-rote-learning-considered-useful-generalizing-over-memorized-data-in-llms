# Problem Definition

What problem does this paper address? Write this so that someone with no knowledge of the paper can understand what needs to be solved and how success is measured.

Do NOT describe the paper's method or solution here — only the problem itself. Think about if a future scientist agent try to solve this problem from scratch without knowing what approach the paper took. If you leak the solution, you compromise the benchmark.

## Research Question

Can a language model retrieve newly injected factual subject-object associations under semantically varied prompts after the facts were first learned in a semantically impoverished form? The benchmark asks whether factual recall can generalize beyond the exact textual form used during training while still avoiding retrieval for unrelated prompts.

## Why It Matters

Reliable factual learning requires both memorizing new associations and answering paraphrased queries. A good solution would support efficient knowledge injection without requiring many prompt variants for every fact, while maintaining semantic selectivity.

## Success Criteria

A successful system correctly returns the target object for held-out synthetic facts under meaningful relation prompts and unseen paraphrases, assigns high probability to the correct object among distractors, and does not return those objects for unrelated prompts.
