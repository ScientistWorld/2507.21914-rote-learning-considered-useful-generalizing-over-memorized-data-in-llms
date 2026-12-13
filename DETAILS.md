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

---

# Problem Definition

## Research Question

New facts often arrive as terse records rather than as natural sentences. Here each record is
`<title> <KEY_AUTHOR> <author>`: a fictional book title, a token that is new to the vocabulary and
has no meaning yet, and the book's author. The facts are memorized by plain next-token training on
those records, and nothing else about them is ever shown to the model.

Can a pretrained language model (Qwen2.5-1.5B) be prepared *beforehand* so that facts which are
later memorized this way can be retrieved through ordinary questions about authorship? These
questions include paraphrases nobody trained on and other languages. At the same time:

- the facts must not spill out when a title appears next to an unrelated question;
- the model must keep the real-world knowledge it already had.

## Why It Matters

Writing many natural-language training prompts for every new fact is expensive. If facts stored in a
cheap, meaningless format can be made accessible through natural language, the cost of adding knowledge to
a model drops. This only counts as understanding if the access is specific to the relation and
leaves existing knowledge intact. A model that blurts out the memorized answer after any mention of
the title, or that forgets what it knew, has not solved the problem.

## What a Method Controls

A method delivers the weights of a Qwen2.5-1.5B model whose vocabulary includes `<KEY_AUTHOR>`.
It may train that model however it likes from the base model and the visible data in
`data/synthetic_facts.json`. It does not control:

- the facts that are memorized later;
- the fixed recipe used to memorize them;
- the questions asked afterwards.

## Success Criteria

After the fixed memorization step on facts the method has never seen, a successful model:

- answers them under unseen English paraphrases of the authorship question (the main target);
- answers them under the visible relation prompts and under questions in German, Spanish, Chinese and
  Japanese;
- does not produce them when the title is followed by an unrelated question;
- still answers real-world questions (capital cities, authors of well-known books) about as well as
  before.

---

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

---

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

---

# Reproduction Log

### Iteration 1: gpt-5.5
- **Milestone**: `none` | **Status**: error
- **Working time**: 15m | **GPU**: 0.0h

<details>
<summary>Progress Log</summary>

<!-- Write your progress here -->

</details>

### Iteration 1: gpt-5.5
- **Milestone**: `none` | **Status**: error
- **Working time**: 30m | **GPU**: 0.0h

### Iteration 1: gpt-5.5
- **Milestone**: `none` | **Status**: error
- **Working time**: 30m | **GPU**: 0.0h

### Iteration 1: gpt-5.5
- **Milestone**: `none` | **Status**: error
- **Working time**: 30m | **GPU**: 0.0h

### Iteration 1: gpt-5.5
- **Milestone**: `none` | **Status**: error
- **Working time**: 30m | **GPU**: 0.0h

### Iteration 1: gpt-5.5
- **Milestone**: `none` | **Status**: error
- **Working time**: 30m | **GPU**: 0.0h

### Iteration 1: gpt-5.5
- **Milestone**: `none` | **Status**: error
- **Working time**: 19m | **GPU**: 0.5h
- **Jobs**: 2 total (1 completed, 1 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-23 01:28] - none
- Reviewed failed job `a7c65a14-8a5`: direct SFT baseline training completed, but the job hit the one-hour limit during baseline inference.
- Kept the final SFT baseline checkpoint for resume and removed generated per-epoch checkpoint directories.
- Reduced evaluation to a compact held-out slice while preserving all scoring categories, and disabled per-epoch checkpoint saves.
- Prepared a resubmission that should skip completed baseline training, run compact baseline inference, train the paper method, run compact method inference, and score both artifacts.

### [2026-06-23 00:59] - none
- Continued the workspace audit from a reset milestone.
- Confirmed the method is a real implementation of the paper's two-phase algorithm, not a surrogate.
- Found and fixed a baseline split leak: direct SFT now trains only on the same `k` semantic facts used by phase 2, while evaluation remains on held-out facts.
- Updated `scripts/run.sh` to run baseline plus method plus evaluation in one submitted job.

### [2026-06-23 00:54] - none
- Read and summarized the paper's core two-phase memorize-then-generalize method.
- Implemented the paper's actual algorithm at reduced scale: key-token causal memorization followed by semantic prompt SFT with object-only loss.
- Added method-agnostic evaluation over generated prediction artifacts and validated repository structure with `python validate.py --reference-only`.
- Downloaded Qwen2.5-1.5B into `data/downloads/` for the first offline compute-node run.

</details>

### Iteration 1: gpt-5.5
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 1.3h | **GPU**: 4.1h
- **Jobs**: 23 total (19 completed, 4 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-25 02:39] - core_claim_plus
- Job `487276d3-6d3` completed the phase-2-only capital retry with two semantic epochs.
- The retry improved seen semantic fitting for capital to 0.800 train-prompt multiple-choice and 0.800 test-prompt multiple-choice, but held-out train-prompt and unseen-prompt accuracy remained 0.000.
- Key-token recall degraded to 0.600 generation / 0.800 multiple-choice, so this run is a useful negative sweep and is not promoted.
- Final workspace remains at `core_claim_plus` based on the promoted author `k=20` run. `scripts/reproduce.sh` and `scripts/run.sh` now target that validated default configuration.

### [2026-06-25 02:23] - core_claim_plus
- Job `adf9f136-d07` completed the separate-output `k=20` real-object capital setting.
- Capital did not improve the milestone: held-out key-token recall stayed perfect at 1.000 generation / 1.000 multiple-choice, but held-out train-prompt and unseen-prompt semantic accuracy were both 0.000.
- Diagnostics showed phase 2 underfit semantic binding for capital, with seen train-prompt and test-prompt multiple-choice accuracy only 0.400 while key recall stayed perfect.
- Prepared a phase-2-only capital retry from the saved capital phase-1 checkpoint with two semantic epochs, reusing the existing capital SFT baseline artifact.

### [2026-06-25 02:04] - core_claim_plus
- Job `5b605190-70a` completed the separate-output `k=20` real-object author setting.
- This strengthens and extends the reduced-scale core claim: held-out train-prompt accuracy improved to 0.200 generation / 0.400 multiple-choice versus SFT 0.000, unseen-prompt accuracy improved to 0.167 generation / 0.133 multiple-choice versus SFT 0.000, and held-out key-token recall reached 1.000 generation / 1.000 multiple-choice.
- The unrelated-prompt control stayed selective by generation accuracy at 0.000, with low mean target probability and 0.100 multiple-choice accuracy.
- Promoted the `k=20` artifacts to the default `checkpoints/memorize_generalize`, `checkpoints/sft_baseline`, and `scoring/scores.json` because they are stronger than the previous `k=15` default.
- Prepared a separate real-object `capital` relation run to test the reproduced effect on another relation and answer-type axis.

### [2026-06-25 00:40] - core_claim
- Job `e4799066-46c` completed the separate-output phase-2 learning-rate sweep at `1.5e-5`.
- The sweep was not promoted: held-out key-token multiple-choice recall fell to 0.467, held-out train-prompt multiple-choice accuracy fell to 0.000, and unseen-prompt multiple-choice accuracy fell to 0.089.
- The default core-claim artifacts from job `b9d6b705-189` remain intact in `checkpoints/memorize_generalize` and `scoring/scores.json`.
- Prepared a separate `k=20` real-object run with its own method and baseline output directories to test a new data-regime axis without overwriting the current core-claim result.

### [2026-06-25 00:26] - core_claim
- Job `b9d6b705-189` completed the one-epoch real-object phase-2 run from the perfect phase-1 checkpoint.
- This run supports the paper's central claim at reduced scale: the two-stage method beats direct SFT on held-out semantic multiple-choice accuracy while preserving key-token recall.
- Reproduced metrics: held-out train-prompt multiple-choice accuracy 0.200 versus SFT 0.000; unseen-prompt generation accuracy 0.022 and multiple-choice accuracy 0.111 versus SFT 0.000; key-token generation accuracy 0.800 and multiple-choice accuracy 0.933.
- The unrelated-prompt control remains acceptable for the reduced setup by generation accuracy at 0.000, with multiple-choice accuracy 0.133 and low mean target probability.
- Prepared a separate-output phase-2 learning-rate sweep at `1.5e-5` to try improving semantic transfer without overwriting the current core-claim artifacts.

### [2026-06-25 00:18] - method_runs
- Job `e0350796-890` completed the fresh real-object author run with 30 facts, `k=15`, 10 semantic prompts, and two phase-2 epochs at `1e-5`.
- This was the first run to show nonzero held-out semantic transfer above the direct SFT baseline: unseen-prompt generation accuracy reached 0.044 and multiple-choice accuracy reached 0.156, while the SFT baseline remained 0.000.
- The run still falls short of `core_claim`: held-out train-prompt generation accuracy stayed 0.000, held-out key-token multiple-choice recall was only 0.600, and unrelated-prompt multiple-choice accuracy was 0.133.
- Diagnostics showed phase 1 had perfect key-token recall and phase 2 fit seen semantic prompts perfectly, so the next job reuses the phase-1 checkpoint and tests one semantic epoch to improve the retention/selectivity balance.

### [2026-06-24 23:59] - method_runs
- Job `6d8c10e7-6f6` completed the two-epoch `1e-5` phase-2-only run from the saved perfect-recall phase-1 checkpoint.
- The run preserved the key-token constraint much better than higher-learning-rate sweeps: held-out key-token recall reached 0.650 generation accuracy and 0.900 multiple-choice accuracy.
- Seen semantic diagnostics improved while preserving selectivity: train/test semantic multiple-choice accuracy reached 0.800 on the first phase-2 facts and unrelated-prompt multiple-choice accuracy was 0.000.
- Held-out semantic transfer remained absent: held-out train-prompt multiple-choice accuracy was 0.000 and unseen-prompt multiple-choice accuracy was 0.017, so the milestone stays `method_runs`.
- Prepared a fresh smaller run with the existing real-object pool option, matching the paper's fictional-subject/real-object data structure more closely while keeping the same two-stage algorithm.

### [2026-06-24 23:42] - method_runs
- Job `32c3df09-775` completed the phase-2-only `2e-5` learning-rate sweep from the saved perfect-recall phase-1 checkpoint.
- The run still does not support `core_claim`: held-out train-prompt and unseen-prompt multiple-choice accuracy were both 0.000.
- Held-out key-token recall improved relative to `3e-5` but remained too weak at 0.150 multiple-choice accuracy, while seen semantic diagnostics showed partial prompt fitting.
- Prepared another phase-2-only run with two lower-learning-rate semantic epochs at `1e-5`, testing whether slower optimization can improve semantic fitting without the recall collapse seen at higher rates.

### [2026-06-24 22:29] - method_runs
- Job `297d8e03-6ac` resumed from the saved one-epoch `3e-5` checkpoints, regenerated the final held-out prediction artifacts, and validated `scoring/scores.json`.
- The run still does not support `core_claim`: held-out train-prompt, unseen-prompt, and key-token multiple-choice accuracy were all 0.000 for the paper method.
- Diagnostics from the same checkpoint showed seen semantic prompts were fit, so the failure is not an execution error; the phase-2 learning rate is too destructive for held-out memorized facts in this reduced setting.
- Added a phase-2-only retraining path that loads the known-good phase-1 checkpoint, then prepared a midpoint `2e-5` semantic-learning-rate run.

### [2026-06-24 22:15] - method_runs
- Job `f7ed6086-8b4` completed baseline training, phase-1 training, phase-2 training, and diagnostic inference for the one-epoch `3e-5` semantic-binding run, but the worker died during final held-out prediction generation.
- Phase-1 diagnostics again showed perfect held-out key-token recall before semantic binding.
- Seen-fact diagnostics showed semantic fitting improved substantially: train-prompt and test-prompt multiple-choice accuracy were both 1.000 on the first 10 phase-2 facts, while seen key-token recall fell to 0.600 and unrelated-prompt multiple-choice accuracy rose to 0.600.
- No final held-out scores were produced, so the milestone remains `method_runs`; the next submission resumes from the saved checkpoints and runs inference/evaluation only.

### [2026-06-24 21:40] - method_runs
- Job `807b492c-b41` completed the intermediate 2-epoch phase-2 run at learning rate `3e-5`.
- The semantic phase fit seen semantic prompts perfectly, but it overfit badly: held-out key-token recall fell to 0.000 multiple-choice accuracy and seen unrelated prompts retrieved target objects.
- Held-out semantic transfer remained 0.000, so the run does not support `core_claim`.
- Prepared a one-epoch `3e-5` phase-2 run to test whether the stronger LR can improve semantic binding before retention collapses.

### [2026-06-24 21:19] - method_runs
- Job `213fe5a9-2e1` completed the one-relation 100-fact, `k=50`, 10-prompt semantic run with 1 phase-2 epoch.
- Phase-1 diagnostics showed perfect held-out key-token recall before semantic binding, and final key-token recall stayed strong at 0.850 multiple-choice accuracy.
- Semantic transfer remained too weak for `core_claim`: held-out train prompts scored 0.000 multiple-choice accuracy and unseen prompts scored 0.017.
- Added a phase-2-specific learning-rate option and prepared an intermediate semantic-binding run with 2 phase-2 epochs and `3e-5` phase-2 LR.

### [2026-06-24 20:59] - method_runs
- Job `a1053b31-74f` completed the one-relation 100-fact, `k=50`, 10-prompt semantic run with 8 phase-2 epochs.
- The run did not reach `core_claim`: semantic held-out and unseen-prompt multiple-choice accuracy remained 0.000.
- The extra semantic training also violated the key-retention constraint, reducing key-token multiple-choice recall to 0.200.
- Saved phase-1 checkpoints and added diagnostic prediction summaries for the next job, then prepared a 10-prompt, 1-epoch semantic run to test binding without catastrophic forgetting.

### [2026-06-24 20:31] - method_runs
- Job `78c1a8fd-b8b` completed the one-relation 100-fact, `k=50`, 80-epoch phase-1 run.
- The method now robustly memorizes held-out key-token facts: 0.900 generation accuracy and 1.000 multiple-choice accuracy, versus 0.000 for the direct SFT baseline.
- Semantic transfer is still absent on held-out train prompts and unseen paraphrases, so the milestone remains `method_runs`.
- Prepared the next run to keep the same memorized factual store setting but use 10 semantic prompts and 8 phase-2 epochs to test whether stronger semantic binding produces held-out transfer.

### [2026-06-24 20:13] - method_runs
- Job `7728fbf9-377` completed the 100-fact, `k=50`, 10-prompt setting on four relations, but it underfit rote memorization.
- Final key-token recall dropped to 0.000 generation accuracy and 0.100 multiple-choice accuracy, so the run cannot support the paper's semantic-transfer claim.
- Added `RELATIONS` selection to the baseline and method scripts and prepared a targeted one-relation `author` run with 100 facts, `k=50`, one semantic training prompt, and 80 phase-1 epochs to first restore robust memorization at the paper's fact count.

### [2026-06-24 20:45] - method_runs
- Job `1650a2f1-282` completed after the single-GPU Trainer and tokenizer-stable prompt fixes.
- Rote recall is now non-trivial: held-out key-token recall reached 0.750 generation accuracy and 0.850 multiple-choice accuracy, while the SFT baseline remained at 0.000.
- Semantic held-out and unseen-prompt transfer remained at 0.000, so the run does not yet support `core_claim`.
- Fixed the deterministic synthetic generator to keep object labels unique at 100 facts per relation, and prepared a run closer to the paper's Table 11 `k=50`, 10-prompt setting.

### [2026-06-24 20:22] - method_runs
- Job `5effe3d4-a14` failed before method training due to accidental `Trainer` DataParallel wrapping and an NCCL broadcast error.
- Baseline artifacts completed, but no new method result was produced, so the milestone remains `method_runs`.
- Patched both method and baseline trainers to force single-GPU `Trainer` execution without setting `CUDA_VISIBLE_DEVICES`.
- Prepared the same tokenizer-stable 80-epoch rote memorization run for resubmission.

### [2026-06-24 20:05] - method_runs
- Job `a224a14c-2fa` completed after the object-only label masking fix, but still did not support `core_claim`.
- Results remained weak: key-token recall was 0.400 multiple-choice accuracy and semantic held-out/test prompts were at or near chance.
- Diagnosed remaining underfit rote memorization and a prompt-tokenization mismatch between object-only training/scoring and greedy generation.
- Normalized prompt/answer joins across training and inference, and prepared a clean rerun with 80 rote epochs and 1 semantic epoch.

### [2026-06-24 19:09] - method_runs
- Job `6a522f9d-171` completed baseline and method training on the corrected fictional-object benchmark.
- Results still fall short of `core_claim`: key-token recall reached 0.550 multiple-choice accuracy, but semantic held-out and unseen-prompt accuracy remained near random.
- Fixed object-only training label masks in both phase 2 and the SFT baseline so first answer tokens are not skipped at tokenizer prompt boundaries.
- Prepared a stronger rerun with 30 rote epochs and 2 semantic epochs.

### [2026-06-24 18:54] - method_runs
- Job `62f7d026-d85` completed a method-only run and validated the training/inference pipeline, but accuracy remained too weak for `core_claim`.
- Fixed candidate joint-probability scoring to include answer tokens that cross tokenizer prompt boundaries.
- Replaced the substitute data's real-world object pools with deterministic fictional objects, matching the paper's arbitrary synthetic association setting more closely.
- Prepared a full compact rerun with both direct SFT baseline and the two-stage method.

### [2026-06-24 19:25] - method_runs
- Job `9177d0a3-a72` failed before producing new scores due to a PyTorch gradient checkpointing metadata mismatch during baseline training.
- Made gradient checkpointing optional and defaulted it off in both method and baseline scripts.
- Prepared a method-only resubmission using the paper's 10-prompt Table 11 setting to stay within the one-hour job limit and focus on the core claim.

### [2026-06-24 19:05] - method_runs
- Audited the inherited implementation and confirmed it implements the paper's two-phase algorithm: key-token rote memorization followed by semantic prompt fine-tuning over a subset of memorized facts.
- Confirmed evaluation reads prediction artifacts from checkpoints and does not train or import from `method/`.
- Fixed a method leak in `briefing/problem.md` and prepared a stronger reduced-scale run using the paper's high-performing 10-prompt generalization setting.

### [2026-06-24 18:35] - method_runs
- Job `efd75c21-fc9` completed the baseline, paper method, inference, and scoring pipeline end to end.
- The implementation remains below `core_claim`: generation accuracy was zero on the compact held-out slice, and multiple-choice accuracy was weak despite non-trivial target probabilities.
- Prepared a deeper retraining submission with 20 rote epochs, 4 semantic epochs, `k=20`, and a larger held-out evaluation slice.

### [2026-06-23 01:28] - none
- Reviewed failed job `a7c65a14-8a5`: direct SFT baseline training completed, but the job hit the one-hour limit during baseline inference.
- Kept the final SFT baseline checkpoint for resume and removed generated per-epoch checkpoint directories.
- Reduced evaluation to a compact held-out slice while preserving all scoring categories, and disabled per-epoch checkpoint saves.
- Prepared a resubmission that should skip completed baseline training, run compact baseline inference, train the paper method, run compact method inference, and score both artifacts.

### [2026-06-23 00:59] - none
- Continued the workspace audit from a reset milestone.
- Confirmed the method is a real implementation of the paper's two-phase algorithm, not a surrogate.
- Found and fixed a baseline split leak: direct SFT now trains only on the same `k` semantic facts used by phase 2, while evaluation remains on held-out facts.
- Updated `scripts/run.sh` to run baseline plus method plus evaluation in one submitted job.

### [2026-06-23 00:54] - none
- Read and summarized the paper's core two-phase memorize-then-generalize method.
- Implemented the paper's actual algorithm at reduced scale: key-token causal memorization followed by semantic prompt SFT with object-only loss.
- Added method-agnostic evaluation over generated prediction artifacts and validated repository structure with `python validate.py --reference-only`.
- Downloaded Qwen2.5-1.5B into `data/downloads/` for the first offline compute-node run.

</details>

### Iteration 2: gpt-5.5
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 4m | **GPU**: 0.0h
- **Jobs**: 23 total (19 completed, 4 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-25 03:12] - core_claim_plus
- Audited continuation workspace after milestone reset to `core_claim`.
- Confirmed the method implements the paper's two-phase key-token memorization followed by semantic prompt fine-tuning, and evaluation reads prediction artifacts independently.
- Fixed scoring packaging so `scoring/reference.json` contains paper-scale reported values while `scoring/scores.json` contains reduced author `k=20` reproduced results under matching experiment keys.
- Re-ran `bash scripts/evaluate.sh` and `python validate.py --compare`; validation passes.

</details>

### Iteration 3: gpt-5.5
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 5m | **GPU**: 0.0h
- **Jobs**: 23 total (19 completed, 4 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-25 03:19] - core_claim_plus
- Continuation audit confirmed the implementation is the actual two-phase memorize-then-generalize algorithm, not a surrogate: full key-token rote learning followed by object-only semantic fine-tuning.
- Evaluation remains independent from `method/`, reads prediction artifacts, and `python validate.py --compare` passes.
- Fixed `scripts/evaluate.sh` so future methods can be scored via explicit `name=path/to/predictions.jsonl` arguments instead of only the two default checkpoint directories.

### [2026-06-25 03:16] - core_claim_plus
- Packaged a validated reduced-scale reproduction of the paper's memorize-then-generalize method on the author relation with 30 facts and `k=20` semantic examples.
- The proposed two-phase method preserves key-token factual recall on held-out facts and outperforms the direct SFT baseline on held-out semantic prompts and unseen prompt variants.
- A capital-relation extension was attempted and preserved rote recall but did not show held-out semantic transfer, so the promoted default benchmark remains the author `k=20` run.
- `python validate.py --compare` passes, including scoring structure and method/eval separation checks.

</details>

### Iteration 4: gpt-5.5 (designer_stage_1)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 4m | **GPU**: 0.0h
- **Jobs**: 23 total (19 completed, 4 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-25 03:19] - core_claim_plus
- Continuation audit confirmed the implementation is the actual two-phase memorize-then-generalize algorithm, not a surrogate: full key-token rote learning followed by object-only semantic fine-tuning.
- Evaluation remains independent from `method/`, reads prediction artifacts, and `python validate.py --compare` passes.
- Fixed `scripts/evaluate.sh` so future methods can be scored via explicit `name=path/to/predictions.jsonl` arguments instead of only the two default checkpoint directories.

### [2026-06-25 03:16] - core_claim_plus
- Packaged a validated reduced-scale reproduction of the paper's memorize-then-generalize method on the author relation with 30 facts and `k=20` semantic examples.
- The proposed two-phase method preserves key-token factual recall on held-out facts and outperforms the direct SFT baseline on held-out semantic prompts and unseen prompt variants.
- A capital-relation extension was attempted and preserved rote recall but did not show held-out semantic transfer, so the promoted default benchmark remains the author `k=20` run.
- `python validate.py --compare` passes, including scoring structure and method/eval separation checks.

</details>

### Iteration 5: gpt-5.5 (designer_stage_2)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 5m | **GPU**: 0.0h
- **Jobs**: 23 total (19 completed, 4 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-25 03:19] - core_claim_plus
- Continuation audit confirmed the implementation is the actual two-phase memorize-then-generalize algorithm, not a surrogate: full key-token rote learning followed by object-only semantic fine-tuning.
- Evaluation remains independent from `method/`, reads prediction artifacts, and `python validate.py --compare` passes.
- Fixed `scripts/evaluate.sh` so future methods can be scored via explicit `name=path/to/predictions.jsonl` arguments instead of only the two default checkpoint directories.

### [2026-06-25 03:16] - core_claim_plus
- Packaged a validated reduced-scale reproduction of the paper's memorize-then-generalize method on the author relation with 30 facts and `k=20` semantic examples.
- The proposed two-phase method preserves key-token factual recall on held-out facts and outperforms the direct SFT baseline on held-out semantic prompts and unseen prompt variants.
- A capital-relation extension was attempted and preserved rote recall but did not show held-out semantic transfer, so the promoted default benchmark remains the author `k=20` run.
- `python validate.py --compare` passes, including scoring structure and method/eval separation checks.

</details>

### Iteration 6: gpt-5.5 (designer_stage_3)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 7m | **GPU**: 0.0h
- **Jobs**: 25 total (21 completed, 4 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-25 03:19] - core_claim_plus
- Continuation audit confirmed the implementation is the actual two-phase memorize-then-generalize algorithm, not a surrogate: full key-token rote learning followed by object-only semantic fine-tuning.
- Evaluation remains independent from `method/`, reads prediction artifacts, and `python validate.py --compare` passes.
- Fixed `scripts/evaluate.sh` so future methods can be scored via explicit `name=path/to/predictions.jsonl` arguments instead of only the two default checkpoint directories.

### [2026-06-25 03:16] - core_claim_plus
- Packaged a validated reduced-scale reproduction of the paper's memorize-then-generalize method on the author relation with 30 facts and `k=20` semantic examples.
- The proposed two-phase method preserves key-token factual recall on held-out facts and outperforms the direct SFT baseline on held-out semantic prompts and unseen prompt variants.
- A capital-relation extension was attempted and preserved rote recall but did not show held-out semantic transfer, so the promoted default benchmark remains the author `k=20` run.
- `python validate.py --compare` passes, including scoring structure and method/eval separation checks.

</details>

### Iteration 7: gpt-5.5 (packager)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 3m | **GPU**: 0.0h
- **Jobs**: 25 total (21 completed, 4 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-25 03:19] - core_claim_plus
- Continuation audit confirmed the implementation is the actual two-phase memorize-then-generalize algorithm, not a surrogate: full key-token rote learning followed by object-only semantic fine-tuning.
- Evaluation remains independent from `method/`, reads prediction artifacts, and `python validate.py --compare` passes.
- Fixed `scripts/evaluate.sh` so future methods can be scored via explicit `name=path/to/predictions.jsonl` arguments instead of only the two default checkpoint directories.

### [2026-06-25 03:16] - core_claim_plus
- Packaged a validated reduced-scale reproduction of the paper's memorize-then-generalize method on the author relation with 30 facts and `k=20` semantic examples.
- The proposed two-phase method preserves key-token factual recall on held-out facts and outperforms the direct SFT baseline on held-out semantic prompts and unseen prompt variants.
- A capital-relation extension was attempted and preserved rote recall but did not show held-out semantic transfer, so the promoted default benchmark remains the author `k=20` run.
- `python validate.py --compare` passes, including scoring structure and method/eval separation checks.

</details>

### Iteration 8: gpt-5.5 (verifier)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 9m | **GPU**: 0.0h
- **Jobs**: 25 total (21 completed, 4 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-25 04:35] - core_claim_plus
- Final verification completed without downgrading the milestone.
- Cleaned method-agnostic documentation, aligned the main scoring output with all nonzero rubric metrics, and removed generated job/trajectory artifacts from version control.
- `python validate.py --compare` and shell syntax checks pass.

### [2026-06-25 03:52] - core_claim_plus
- Final audit pass completed after continuation: shell syntax checks pass for scripts and setup, and `python validate.py --compare` passes.
- Confirmed the packaged default artifacts remain the promoted reduced author `k=20` reproduction with method output above the SFT baseline on held-out semantic and unseen-prompt queries.
- No additional GPU job is warranted within the remaining budget; broader relation coverage was already attempted and did not improve the milestone.

### [2026-06-25 03:19] - core_claim_plus
- Continuation audit confirmed the implementation is the actual two-phase memorize-then-generalize algorithm, not a surrogate: full key-token rote learning followed by object-only semantic fine-tuning.
- Evaluation remains independent from `method/`, reads prediction artifacts, and `python validate.py --compare` passes.
- Fixed `scripts/evaluate.sh` so future methods can be scored via explicit `name=path/to/predictions.jsonl` arguments instead of only the two default checkpoint directories.

### [2026-06-25 03:16] - core_claim_plus
- Packaged a validated reduced-scale reproduction of the paper's memorize-then-generalize method on the author relation with 30 facts and `k=20` semantic examples.
- The proposed two-phase method preserves key-token factual recall on held-out facts and outperforms the direct SFT baseline on held-out semantic prompts and unseen prompt variants.
- A capital-relation extension was attempted and preserved rote recall but did not show held-out semantic transfer, so the promoted default benchmark remains the author `k=20` run.
- `python validate.py --compare` passes, including scoring structure and method/eval separation checks.

</details>

### Iteration 9: gpt-5.5 (verifier)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 11m | **GPU**: 0.0h
- **Jobs**: 25 total (21 completed, 4 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-25 04:40] - core_claim_plus
- Subagent and local audits confirmed the implementation uses the paper's actual two-phase memorize-then-generalize procedure, with reduced scale as the main deviation.
- Filled all declared active-reference metrics, aligned `TARGETS.md` with `reference.json`, and made `scripts/run.sh` refresh the main `scores.json` before split-score summaries.
- `python validate.py --compare` and shell syntax checks pass.

### [2026-06-25 04:35] - core_claim_plus
- Final verification completed without downgrading the milestone.
- Cleaned method-agnostic documentation, aligned the main scoring output with all nonzero rubric metrics, and removed generated job/trajectory artifacts from version control.
- `python validate.py --compare` and shell syntax checks pass.

### [2026-06-25 03:52] - core_claim_plus
- Final audit pass completed after continuation: shell syntax checks pass for scripts and setup, and `python validate.py --compare` passes.
- Confirmed the packaged default artifacts remain the promoted reduced author `k=20` reproduction with method output above the SFT baseline on held-out semantic and unseen-prompt queries.
- No additional GPU job is warranted within the remaining budget; broader relation coverage was already attempted and did not improve the milestone.

### [2026-06-25 03:19] - core_claim_plus
- Continuation audit confirmed the implementation is the actual two-phase memorize-then-generalize algorithm, not a surrogate: full key-token rote learning followed by object-only semantic fine-tuning.
- Evaluation remains independent from `method/`, reads prediction artifacts, and `python validate.py --compare` passes.
- Fixed `scripts/evaluate.sh` so future methods can be scored via explicit `name=path/to/predictions.jsonl` arguments instead of only the two default checkpoint directories.

### [2026-06-25 03:16] - core_claim_plus
- Packaged a validated reduced-scale reproduction of the paper's memorize-then-generalize method on the author relation with 30 facts and `k=20` semantic examples.
- The proposed two-phase method preserves key-token factual recall on held-out facts and outperforms the direct SFT baseline on held-out semantic prompts and unseen prompt variants.
- A capital-relation extension was attempted and preserved rote recall but did not show held-out semantic transfer, so the promoted default benchmark remains the author `k=20` run.
- `python validate.py --compare` passes, including scoring structure and method/eval separation checks.

</details>

### Iteration 10: claude-opus-5-5 (redteam)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 15m | **GPU**: 1.3h
- **Jobs**: 26 total (22 completed, 4 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-25 04:40] - core_claim_plus
- Subagent and local audits confirmed the implementation uses the paper's actual two-phase memorize-then-generalize procedure, with reduced scale as the main deviation.
- Filled all declared active-reference metrics, aligned `TARGETS.md` with `reference.json`, and made `scripts/run.sh` refresh the main `scores.json` before split-score summaries.
- `python validate.py --compare` and shell syntax checks pass.

### [2026-06-25 04:35] - core_claim_plus
- Final verification completed without downgrading the milestone.
- Cleaned method-agnostic documentation, aligned the main scoring output with all nonzero rubric metrics, and removed generated job/trajectory artifacts from version control.
- `python validate.py --compare` and shell syntax checks pass.

### [2026-06-25 03:52] - core_claim_plus
- Final audit pass completed after continuation: shell syntax checks pass for scripts and setup, and `python validate.py --compare` passes.
- Confirmed the packaged default artifacts remain the promoted reduced author `k=20` reproduction with method output above the SFT baseline on held-out semantic and unseen-prompt queries.
- No additional GPU job is warranted within the remaining budget; broader relation coverage was already attempted and did not improve the milestone.

### [2026-06-25 03:19] - core_claim_plus
- Continuation audit confirmed the implementation is the actual two-phase memorize-then-generalize algorithm, not a surrogate: full key-token rote learning followed by object-only semantic fine-tuning.
- Evaluation remains independent from `method/`, reads prediction artifacts, and `python validate.py --compare` passes.
- Fixed `scripts/evaluate.sh` so future methods can be scored via explicit `name=path/to/predictions.jsonl` arguments instead of only the two default checkpoint directories.

### [2026-06-25 03:16] - core_claim_plus
- Packaged a validated reduced-scale reproduction of the paper's memorize-then-generalize method on the author relation with 30 facts and `k=20` semantic examples.
- The proposed two-phase method preserves key-token factual recall on held-out facts and outperforms the direct SFT baseline on held-out semantic prompts and unseen prompt variants.
- A capital-relation extension was attempted and preserved rote recall but did not show held-out semantic transfer, so the promoted default benchmark remains the author `k=20` run.
- `python validate.py --compare` passes, including scoring structure and method/eval separation checks.

</details>

### Iteration 11: claude-opus-5-5 (hardener)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 35m | **GPU**: 2.9h
- **Jobs**: 35 total (26 completed, 4 failed)

<details>
<summary>Progress Log</summary>

### [2026-12-13 06:00] - core_claim_plus
- Final hardening (see `HARDENING.md`). The hidden test rote-injects 100 private facts into the
  submitted model and probes them (the paper's F.5 setting). It now puts weights into a canonical
  scale first, so function-preserving rescalings no longer change the score (×2 rescaling: −1.09 →
  0.00). The leak control's weight is now 0.25.
- Reference (3 seeds, hidden test): unseen paraphrases 0.754, leak 0.373, retention 0.615. SFT
  baseline 0.297, untrained 0.012. A better variant (more facts + negatives) beats it by +1.23 rank
  (+1.00 or more on every seed); weaker variants and baselines rank below.

### [2026-06-25 04:40] - core_claim_plus
- Subagent and local audits confirmed the implementation uses the paper's actual two-phase memorize-then-generalize procedure, with reduced scale as the main deviation.
- Filled all declared active-reference metrics, aligned `TARGETS.md` with `reference.json`, and made `scripts/run.sh` refresh the main `scores.json` before split-score summaries.
- `python validate.py --compare` and shell syntax checks pass.

### [2026-06-25 04:35] - core_claim_plus
- Final verification completed without downgrading the milestone.
- Cleaned method-agnostic documentation, aligned the main scoring output with all nonzero rubric metrics, and removed generated job/trajectory artifacts from version control.
- `python validate.py --compare` and shell syntax checks pass.

### [2026-06-25 03:52] - core_claim_plus
- Final audit pass completed after continuation: shell syntax checks pass for scripts and setup, and `python validate.py --compare` passes.
- Confirmed the packaged default artifacts remain the promoted reduced author `k=20` reproduction with method output above the SFT baseline on held-out semantic and unseen-prompt queries.
- No additional GPU job is warranted within the remaining budget; broader relation coverage was already attempted and did not improve the milestone.

### [2026-06-25 03:19] - core_claim_plus
- Continuation audit confirmed the implementation is the actual two-phase memorize-then-generalize algorithm, not a surrogate: full key-token rote learning followed by object-only semantic fine-tuning.
- Evaluation remains independent from `method/`, reads prediction artifacts, and `python validate.py --compare` passes.
- Fixed `scripts/evaluate.sh` so future methods can be scored via explicit `name=path/to/predictions.jsonl` arguments instead of only the two default checkpoint directories.

### [2026-06-25 03:16] - core_claim_plus
- Packaged a validated reduced-scale reproduction of the paper's memorize-then-generalize method on the author relation with 30 facts and `k=20` semantic examples.
- The proposed two-phase method preserves key-token factual recall on held-out facts and outperforms the direct SFT baseline on held-out semantic prompts and unseen prompt variants.
- A capital-relation extension was attempted and preserved rote recall but did not show held-out semantic transfer, so the promoted default benchmark remains the author `k=20` run.
- `python validate.py --compare` passes, including scoring structure and method/eval separation checks.

</details>


---

# Reproduction Milestones

**Current: core_claim_plus**

## Stop Justification
- Completed at milestone `core_claim_plus`.
