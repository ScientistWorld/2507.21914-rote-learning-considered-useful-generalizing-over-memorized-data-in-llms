# Overview

- **Paper ID:** 2507.21914
- **Title:** Rote Learning Considered Useful: Generalizing Over Memorized Data in LLMs
- **Domain:** Language model factual learning
- **TL;DR:** LLMs can first memorize synthetic facts through meaningless key tokens and then generalize those facts to natural-language prompts after minimal semantic fine-tuning.

## Short Summary

The paper asks whether rote memorization necessarily blocks generalization in factual learning.
Models first memorize subject-object pairs joined by a new, meaningless key token. They are then
fine-tuned on a few of those facts with natural-language relation prompts. After the second phase,
the remaining memorized facts can be retrieved with unseen prompt variants and in other languages,
while unrelated prompts stay largely controlled.

## Key Results (paper, Qwen2.5-1.5B, averaged over five relations)

- Table 11: Phase 2 on k = 50 facts reaches 0.763 unseen-test-prompt accuracy with 1 training
  prompt and 0.907 with 10. With k = 100 and 10 prompts it reaches 0.948.
- Table 12: direct supervised fine-tuning on the facts reaches 0.524 with 1 prompt (10 epochs) and
  0.912 with 10 prompts (1 epoch).
- Table 7: test-prompt generation accuracy is 0.38 after rote memorization and 0.75 after Phase 2.
  Unrelated prompts rise from 0.03 to 0.26.
- MMLU: 0.39 for the base model, 0.33 after rote memorization, 0.40 after Phase 2.

## This Gym (hidden test, author relation)

The hidden test rote-memorizes 100 private facts with a fixed 3-epoch recipe, then queries them with
private paraphrases. On that test:

| Model | Unseen-paraphrase accuracy |
|---|---|
| Reproduced method (3 seeds) | 0.754 |
| Supervised fine-tuning baseline | 0.297 |
| Untrained model | 0.012 |

The reproduced method's unrelated-prompt leak is 0.373, and it keeps 0.615 of the real-world facts
against the base model's 0.800.
