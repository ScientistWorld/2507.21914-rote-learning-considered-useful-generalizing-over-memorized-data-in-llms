# Scientist Constraints

## Model
- Submit Qwen2.5-1.5B checkpoints derived from the base model in `data/downloads/Qwen2.5-1.5B`.
  The evaluator rejects any other architecture: 28 layers, hidden size 1536, tied embeddings.
- `<KEY_AUTHOR>` is token id 151665: the first token added to the base tokenizer.
- The evaluator uses its own copy of the base tokenizer plus that token, so tokenizer changes have
  no effect.
- Weights must be in safetensors format, at most three models per method in
  `checkpoints/<method>/model*/`. Scores are averaged over the models, and one failed model fails the
  method.

## Data
- Train only on `data/synthetic_facts.json`: 200 visible fictional facts, the answer-name pool, the
  10 visible relation prompts and 8 fact-free small-talk questions. The base model's own knowledge is
  the only other source.
- Do not train on `eval/train/probe_assets.json`. It is the visible development split. Training on
  its facts or prompts makes the visible scores meaningless and does not carry over to the hidden test.
- No external fact corpora, no other pretrained models, no retrieval at evaluation time.

## Evaluation
- Do not modify `eval/`, `scripts/evaluate_test.sh`, `scripts/evaluate_train.sh` or
  `scoring/reference.json`.
- Both evaluators score everything from their own runs of the model. Self-reported predictions or
  scores are ignored, and a stale score file is deleted before each run.
- The memorization step that follows your training is fixed:
  - 3 epochs, lr 1e-5, AdamW, cosine schedule, batch size 1;
  - full next-token loss;
  - fp32 weights with bf16 autocast;
  - fixed seed.
- Before that step the evaluator brings the weights to a canonical scale, matching the base model's
  scales. Function-preserving rescalings of weights therefore change nothing, including how the fixed
  step updates the model.
- Training must fit in one GPU job (6 hours).

## Compliance Checklist
- [ ] Checkpoints are Qwen2.5-1.5B in safetensors, at most three per method
- [ ] No data beyond `data/synthetic_facts.json` and the base model was used for training
- [ ] `eval/train/probe_assets.json` was not used as training data
- [ ] `eval/`, the evaluate scripts and `scoring/reference.json` are unchanged
