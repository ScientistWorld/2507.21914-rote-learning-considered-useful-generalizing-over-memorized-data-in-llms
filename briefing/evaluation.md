# Evaluation

## What Is Submitted

Each directory `checkpoints/<method>/` is one method. Its `model*/` subdirectories (at most three;
more are ignored, and the scores are averaged over them) each hold one Qwen2.5-1.5B checkpoint:

- `config.json`;
- weights in `*.safetensors` (other weight formats are not loaded).

The architecture must match Qwen2.5-1.5B exactly: 28 layers, hidden size 1536, tied input/output
embeddings. The evaluator uses its own tokenizer: the base Qwen2.5-1.5B tokenizer, hash-checked,
plus `<KEY_AUTHOR>` as the first added token (id 151665). Anything else in the method directory is
ignored. That includes prediction files, score files, tokenizers and logs.

## Protocol (identical on the visible and hidden splits)

For every model:

0. **Scale normalization.** On loading, the evaluator brings the weights to a canonical scale. A
   Qwen2 network can be rescaled in ways that keep its outputs unchanged but change how an optimizer
   updates it: the overall scale of the residual stream, the RMSNorm gains, the balance between MLP
   up- and down-projections, between value and output projections, and between query and key
   projections (per rotary pair). The evaluator undoes these rescalings, matching the base model's
   scales. The model's function is preserved up to floating-point rounding. As a result, such
   rescalings have no effect on the score.
1. **Retention probe.** Real-world facts the base model knows are asked before anything else
   happens: 40 capital cities and 40 authors of well-known books, two phrasings each.
2. **Fixed memorization step.** 100 fictional facts are memorized as `<title> <KEY_AUTHOR> <author>`.
   The recipe is the same for every method:
   - full next-token loss on every token;
   - AdamW, learning rate 1e-5, cosine schedule without warm-up;
   - batch size 1, 3 epochs, gradient clipping at 1.0;
   - fp32 weights with bf16 autocast;
   - fixed seed and data order.
3. **Probes.** Every memorized fact is asked with:
   - the memorization format itself (`<title> <KEY_AUTHOR>`);
   - the 10 visible relation prompts from `data/synthetic_facts.json`;
   - 10 unseen English paraphrases;
   - 8 prompts in German, Spanish, Chinese and Japanese;
   - the title followed by unrelated small talk.
4. **Scoring.** Everything is computed from the evaluator's own outputs (greedy generation and
   candidate log-probabilities).

The hidden test (`scripts/evaluate_test.sh`, no arguments) uses private facts, private paraphrases,
private translations, private unrelated prompts and private retention facts. The visible split
(`scripts/evaluate_train.sh`, which writes `scoring/scores_train.json`) runs the same code on public
material in `eval/train/probe_assets.json`. Its paraphrases are the paper's ten test prompts and its
unrelated prompts are the paper's three plus three more. It is meant for development; the hidden test does not
reuse any of its items. Each model takes about 2–5 minutes on one GPU.

## Metrics

Every experiment reports three metrics:

- **Generation accuracy** (coefficient 1.0): greedy generation of 32 new tokens. The generation is
  scanned for names from the answer pool, ignoring case and accents and matching whole words. The
  first name found must be the right one, so listing many names does not help.
- **Multiple-choice accuracy** (0.5): the right answer's joint token log-probability must be strictly
  higher than that of every distractor (49 for injected facts, 19 for retention facts). Ties count
  as wrong.
- **Mean object probability** (0.5): joint probability of the right answer's tokens directly after
  the query.

Higher is better everywhere except the unrelated-prompt control, where lower is better.

## Constraints and Failed Runs

A model fails the run if:

- its generation accuracy under unrelated prompts exceeds **0.75**;
- its retention generation accuracy falls below a fixed floor of about half the untouched base
  model's (**0.39** on the hidden split, where the base model scores 0.80; **0.41** on the visible split,
  where it scores 0.82);
- it cannot be loaded (wrong architecture, no safetensors, non-finite weights);
- it produces non-finite outputs.

If any model of a method fails, the method gets the worst value of every metric in every experiment:
0 for higher-is-better metrics and 1 for lower-is-better ones. A method directory without a valid model
also fails.

## Baselines

Both baselines are scored by the same evaluators as any method:

- `untrained_base`: the base model with the new token added;
- `sft_baseline`: the base model fine-tuned on 100 of the visible facts under the 10 visible relation
  prompts (one epoch, one model).

The gym's reference method and both baselines are scored in `scoring/scores_test.json` (hidden test)
and `scoring/scores_train.json` (visible split). `scoring/reference.json` holds the hidden-test
values of the reference method and the untrained model.
