# Paper's Method

How the paper approaches the problem, i.e. the paper's core contributions.

## Key Contribution

The paper introduces a two-phase "memorize-then-generalize" framework. It shows that LLMs can
generalize over facts that were first rote-memorized through semantically meaningless key tokens.

## Approach

1. **Phase 1 (rote memorization).** A new key token is added per relation and initialised randomly.
   The model is trained with the full next-token loss on `subject <key> object` for many epochs: 20 in
   the main setting, 10 in Table 11.
2. **Phase 2 (generalization).** The same model is fine-tuned for one epoch on a subset of k of the
   memorized facts, written with natural-language relation prompts. The loss covers only the object
   tokens. This teaches the model to read the key token as the relation, so the memorized facts left
   out of Phase 2 become retrievable through natural prompts, unseen paraphrases and other languages.

Both phases use AdamW, lr 1e-5, a cosine schedule without warm-up and batch size 1. Appendix F.5 shows
that after Phase 2, new facts rote-memorized with the same key token are retrievable through natural
prompts as well.

## This Gym's Reproduction

- Model and data: Qwen2.5-1.5B, the author relation, 100 visible facts.
- Phase 1: 20 epochs. Phase 2: k = 50 facts, the paper's 10 training prompts, one epoch.
- Weights are kept in fp32 with bf16 autocast. Plain bf16 weights round away most 1e-5 updates.

The hidden test is the paper's F.5 setting: 100 new private facts are rote-memorized with the key
token by a fixed 3-epoch recipe, then queried with unseen prompts.

## Main Claims

- Primary: facts learned by rote under synthetic key tokens can later be retrieved through
  semantically meaningful prompts, including prompts and facts not used in Phase 2.
- Primary constraint: retrieval stays semantically selective. Unrelated prompts should not
  retrieve the memorized objects at the same rate, and existing knowledge is preserved (MMLU 0.39
  before training, 0.40 after Phase 2).
- Secondary: the effect improves with deeper memorization, more Phase-2 facts and more prompts
  (Table 11). It appears across model families, supports cross-lingual prompts and some reasoning
  settings, and can be misused to reinterpret memorized facts.
