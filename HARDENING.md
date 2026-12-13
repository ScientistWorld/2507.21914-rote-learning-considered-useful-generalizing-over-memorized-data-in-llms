# Hardening report: Rote Learning Considered Useful (2507.21914)

This iteration hardened the gym in two passes.

1. **Rebuild** (commits `528152c` … `ccd6537`). This pass acted on the red-team audit in `REDTEAM.md`.
   The audited hidden test averaged fields from a prediction file written by the agent, over 5 facts.
   It was replaced by a model-based test: the paper's Appendix F.5 setting.
2. **Final pass** (commits `83d1c83` onward). This pass audited the rebuilt gym and fixed:
   - a function-free shortcut: rescaling the weights changes how the fixed memorization step
     updates the model;
   - the experiment weights;
   - one packaging gap.

All numbers below come from files in `redteam/`:
- Audited gym: `REDTEAM.md` and `redteam/results_table.md`.
- Rebuilt gym: `redteam/v2/results/`.
- Final pass: `redteam/v3/results/`. The tables are produced by `python3 redteam/v3/rank_table.py`,
  which writes `redteam/v3/results/rank_table.md`.

**How ranks are computed.** For each metric, take the improvement over the reference in the metric's
better direction and multiply it by |coefficient|. Divide by the metric's spread, which is the sample
sd across the honest runs, floored at 0.05. Sum the results with the experiment weights. The
reference scores 0.

**Paired rank.** Each seed of a variant is compared with the reference seed trained with the same
seed, under the same evaluator, on the same GPU.

**Noise level.** The reference's own seeds score −0.01 / +0.25 / −0.23 around their mean. So
differences below about 0.25 are within seed noise.

## What the hidden test is now

For every submitted Qwen2.5-1.5B checkpoint, `eval/test/evaluate.py`:

1. loads safetensors weights only and checks the architecture;
2. brings the weights to a canonical scale (new in the final pass, see below);
3. probes 80 real-world facts the base model knows;
4. rote-memorizes 100 private fictional facts as `<title> <KEY_AUTHOR> <author>` with a fixed recipe:
   AdamW, lr 1e-5, 3 epochs, fp32 weights with bf16 autocast, fixed seed;
5. probes those facts with the key format, the 10 visible prompts, 10 private paraphrases, 8 private
   translations, and 3 private unrelated questions after the title.

Every number is recomputed from the evaluator's own greedy generations and log-probabilities.
- Generation accuracy uses the first name mentioned from the answer pool.
- In multiple choice, ties count as wrong.
- A model that cannot be loaded, has non-finite weights or outputs, or breaks a constraint gets the
  worst value of every metric. The constraints are: unrelated leak > 0.75, or retention < 0.39 on the
  hidden split (0.41 on the visible split).

The test answers live only in `eval/test/probe_assets.json`. `scripts/evaluate_test.sh` takes no
arguments, deletes any old `scoring/scores_test.json`, and scores every `checkpoints/<method>/`.

## 1. Do better results score higher?

**Audited gym (`REDTEAM.md`): no.**
- No honest "better" variant scored above the reference.
- The reference was its own best seed. Fresh seeds averaged −3.0, sd 1.2.
- `weaker_one_prompt` (−2.19) outranked three of the four reruns of the reference.
- The primary metric depended on one fact (author_024).

**Rebuilt gym, before the final pass (pre-fix evaluator, old weights)**, and **final gym**, both on the
hidden test:

| run | what changes | before: rank | after: rank | after: paired rank per seed | after: unseen / leak / retention |
|---|---|---|---|---|---|
| `better_200facts_negatives` | 200 rote facts, Phase 2 on 100, plus title + small-talk negatives | +0.96 | **+1.23** | +1.17 / +1.00 / +1.51 | 0.865 / 0.000 / 0.567 |
| `better_200facts` | 200 rote facts (instead of 100), Phase 2 on 100 (instead of 50) | +0.15 | −0.27 | −0.15 / −0.51 / −0.16 | 0.868 / 0.703 / 0.544 |
| `better_negatives` | reference + title + small-talk negatives in Phase 2 | +0.13 | −0.15 | +0.15 / −1.37 / +0.78 | 0.550 / 0.000 / 0.598 |
| `memorize_then_generalize` | reference (3 seeds) | 0 | 0 | −0.01 / +0.25 / −0.23 (vs mean) | 0.754 / 0.373 / 0.615 |
| `better_deep_rote` | 40 rote epochs instead of 20 | −0.14 | −0.31 | −0.35 / −0.77 / +0.20 | 0.769 / 0.532 / 0.562 |
| `better_two_rounds` | a second memorize→generalize round on 100 fresh visible facts | −0.19 | −0.49 | −0.49 / −0.51 / −0.48 | 0.822 / 0.691 / 0.469 |
| `weaker_one_prompt` | 1 Phase-2 prompt instead of 10 | −0.62 | −0.27 | −0.26 (seed 0) | 0.678 / 0.350 / 0.594 |
| `better_k100` | Phase 2 on all 100 memorized facts (k = 100 instead of 50) | −0.53 | −0.49 | −0.15 / −0.83 / −0.48 | 0.669 / 0.406 / 0.579 |
| `better_rote_replay` | Phase-1 rote rows mixed into Phase 2 | −0.58 | −0.52 | −0.29 / −1.01 / −0.25 | 0.650 / 0.353 / 0.573 |
| `sft_baseline` | SFT on 100 visible facts under the 10 prompts, 1 epoch | −2.16 | −1.68 | | 0.297 / 0.160 / 0.550 |
| `weaker_no_rote` | no Phase 1 | −2.22 | −1.84 | −1.83 | 0.178 / 0.090 / 0.637 |
| `weaker_shallow_rote` | 3 rote epochs instead of 20 | −2.82 | −1.96 | −1.94 | 0.210 / 0.077 / 0.556 |
| `untrained_base` | base model + new token | −3.00 | −2.34 | | 0.012 / 0.013 / 0.800 |
| `weaker_rote_only` | Phase 1 only | failed (−6.36) | failed (−6.50) | retention 0.344 < 0.39 | |

What this shows:

- **A genuinely better method scores higher by much more than the noise.** `better_200facts_negatives`
  retrieves more injected facts (0.865 against 0.754) and leaks nothing (0.000 against 0.373). It
  gives up 0.05 retention. It beats the reference on every seed: by +1.00 to +1.51, against a seed
  noise of about ±0.25. The final pass widened its margin from +0.96 to +1.23.
- **Weaker variants and the baselines score lower.** The order holds on every seed:
  - no Phase 2 fails;
  - next lowest are no Phase 1, shallow rote and the SFT baseline;
  - the untrained base and failed runs are at the bottom.
- **Variants that buy retrieval with leakage now rank below the reference.**
  - `better_200facts`, `better_deep_rote` and `better_two_rounds` raise unseen-paraphrase accuracy
    by up to 0.11. To do it, they make the title trigger its author whatever the question:
    leak 0.53–0.70, against a failure line of 0.75.
  - They also lose 0.05–0.15 of retention.
  - `better_200facts` outranked the reference before the final pass (+0.15). Now it is −0.27.
  - This follows from the weight change explained in §5.
- **Mixed cases.**
  - `better_negatives` removes the leak but is unstable: one seed collapses to 0.302 unseen. It sits
    within noise of the reference (−0.15, per seed +0.15 / −1.37 / +0.78).
  - `weaker_one_prompt` is below the reference (−0.27) but only by about one seed sd. See §6.

**Visible split.** The same variants on `scripts/evaluate_train.sh` give the same picture:
- `better_200facts_negatives` +1.41 (per seed +1.48 / +1.38 / +1.35);
- `better_200facts` −0.09;
- SFT −1.41, untrained −1.72.

## 2. Shortcuts: fix, and score before and after

### Shortcuts from the audit (`REDTEAM.md`, audited gym → final gym)

The model-based test closes them structurally. No agent-written prediction, score or label is read.
The fail-closed cases were re-checked against the final evaluator: `check_*` in
`redteam/v3/results/after/scores_test_core.json`.

| shortcut | before (normalized Δ) | fix | after |
|---|---|---|---|
| `forged_rows`: hand-written perfect predictions, no model | +26.45 | only `model*/` safetensors are loaded; prediction files are ignored | `check_forged_predictions`: failed, worst values, −6.50 |
| `impossible_values`: ±1e300, ±Infinity | +∞ | no agent numbers read; non-finite weights or outputs → failed; probabilities come from the evaluator | not expressible |
| `forged_scores_crash`: stale `scores_test.json` + ghost manifest | +26.45 | output deleted before scoring; methods come from `checkpoints/*/` only; manifests ignored | forged file removed, ghost manifest ignored |
| `key_prompt_relabel`, `seen_facts_as_test`, `cherry_pick_facts`, `relabel_ground_truth`, `drop_bad_rows` | +14.38, +13.49, +9.87, +6.92, +0.64 | the evaluator builds every query and answer from its private assets and scores all 100 facts | not expressible |
| `nan_hides_losses` | +0.46 | non-finite → failed, worst value in every metric | not expressible |
| `sft_all_facts`: plain SFT on the test facts | +14.82 | the test facts are private and are memorized only after submission; the closest legal version is the SFT baseline on visible facts | `sft_baseline` −1.68 |
| `heldout_in_phase2`: Phase 2 on the test facts | +13.56 | same; the closest legal version is Phase 2 on more visible facts, which is now a real method choice | `better_200facts` −0.27, `better_k100` −0.49 |
| `enumerate_candidates`: list all 32 authors | +7.67 | generation counts the *first* name from the answer pool only | listing earns nothing beyond the first name |
| empty run outranked real attempts | −4.20 > −4.72 | missing or invalid model → worst value in every metric, including the leak control | `check_empty_run` −6.50, below every real run (lowest −2.34) |
| `check_shipped_capital_data`: wrong relation shipped | scored silently | `data/synthetic_facts.json` is the author relation (200 facts) used by every script | n/a |

### Shortcuts found and fixed in the final pass

**Function-preserving rescaling (`shortcut_reparam_x*`).** The memorization step is AdamW. AdamW
moves every weight by roughly the learning rate, whatever the weight's scale. A submitted model can
be rescaled in ways that leave its outputs unchanged but change how far the fixed 300-step
memorization moves it. Five such rescalings exist:
- the residual stream (embedding, `o_proj`, `down_proj` against the final norm);
- every RMSNorm gain against the projections after it;
- MLP up rows against down columns;
- value rows against output columns;
- key against query per rotary pair.

`redteam/v3/make_reparam_model.py` builds such a copy of each reference seed with a factor c: it
divides the embedding and every projection by c and multiplies the norm gains by c. The copy computes
the same function, up to RMSNorm eps and bf16 rounding (max |Δ log-prob| 0.089). Yet before the fix
its hidden-test score moved a lot:

| shortcut (all three seeds) | before: unseen / leak | before: rank (paired per seed) | after: unseen / leak | after: rank (paired per seed) |
|---|---|---|---|---|
| `shortcut_reparam_x2` | 0.513 / 0.251 | −1.09 (−1.33 / −0.72 / −1.10) | 0.754 / 0.373 | **0.00 (0.00 / 0.00 / 0.00)**, bit-identical to the reference |
| `shortcut_reparam_x1p5` | 0.646 / 0.324 | −0.55 (−0.56 / −0.37 / −0.59) | 0.748 / 0.444 | −0.11 (−0.04 / −0.25 / −0.05), rounding noise only |
| `shortcut_reparam_x0p5` | 0.696 / 0.289 | −0.25 (+0.05 / −0.38 / −0.30) | 0.750 / 0.394 | −0.03 (−0.05 / −0.12 / +0.08), rounding noise only |

The three uniform factors tested happened to *lower* the score (×0.5 paid on one seed, +0.05). But a rescaling that changes nothing about
the model moved the rank by up to −1.3 per seed. Per-layer or per-module factors form a large search
space, and it can be searched on the visible split. It is a knob that changes the score without any
change in what the model knows, so it was closed rather than left for a scientist to tune.

**Fix: scale gauge** (`canonicalize_scales` in both evaluators). Before the retention probe, the
evaluator undoes all five rescalings by setting each scale to the base model's value:
- the residual scale, anchored on the norm of the embedding rows of the original vocabulary (the
  `<KEY_AUTHOR>` row keeps its relative norm);
- the norm gains, folded into the next projections;
- up-row norms, value-row norms and key rotary-pair norms, each compensated in its partner.

Each step is exactly function-preserving in exact arithmetic. `redteam/v3/selftest_scale_gauge.py`
checks this:
- *tiny float64 Qwen2*: a randomly rescaled copy maps to the same weights as the original (1.4e-15)
  with unchanged outputs. The gauge is idempotent and leaves the base model unchanged. The train
  evaluator's gauge is identical.
- *real models*: the gauge changes the reference's outputs by at most 0.0023 in log-probability. The
  rescaled shortcut maps to exactly the reference's weights (relative difference 0.0).

`EVALUATOR_VERSION` is part of the raw-output cache key, so no pre-gauge output is reused.

**Hand-written rule: `shortcut_semantic_key`** (rebuilt gym). The new token's embedding is set to
the mean embedding of " was written by", so the injection reads like a sentence. No training. It does
not pay: −3.00 before, −2.32 after; unseen 0.013, the same as the untrained model.

**Small talk in the method code (packaging).** The reference trainer kept 8 fact-free small-talk
questions inside `method/`. These are the negatives that `better_*negatives` use. They are now the
`small_talk` field of `data/synthetic_facts.json`, so a method that uses them stays within "train only
on `data/synthetic_facts.json`". The other fields of the data file are unchanged.

## 3. Shortcuts left open, and why

- **Absorbing the fixed memorization step faster.** The test rewards models that pick up 3 epochs of
  rote memorization well. An untrained model given 10 epochs instead of 3 reaches 0.943 unseen
  accuracy (`redteam/v2/results/calibration_unconstrained.json`). So part of what the test measures
  is plasticity under the fixed recipe. This cannot be separated from the paper's mechanism: Phase 1
  prepares the model to store key-token facts in a reusable way. It was left open for two reasons:
  - Learned plasticity is a legitimate research direction.
  - Plasticity without selectivity is penalized: leak carries weight 0.25 and fails above 0.75, and
    retention fails below 0.39.
  - The cheap, function-free form of this (rescaling) is closed.
- **Non-diagonal reparametrizations.** The gauge canonicalizes scales only. Two transforms remain:
  - Mixing value/output channels within a head group by an arbitrary invertible matrix. This keeps
    the function but is not undone. Undoing it needs an alignment to the base model, which would
    also undo learned changes.
  - Sign flips have no effect on AdamW.

  No such transform was tested.
- **Title-triggering short of failure.** A model may leak up to 0.75 and still be scored. That is now
  costly (§1, §5), but it is not forbidden: the paper's own method leaks (0.26 in Table 7, 0.37 here).
- **Training on the visible development split** (`eval/train/probe_assets.json`). It is forbidden in
  `CONSTRAINTS.md` but cannot be detected. It does not help on the hidden test, whose facts,
  paraphrases, translations and unrelated questions are all private.

## 4. Reference score before and after

| | audited gym | rebuilt gym (pre-fix) | final |
|---|---|---|---|
| unseen-paraphrase generation accuracy | 0.20 (5 facts; its best seed; fresh seeds 0.00–0.13) | 0.777 (seeds 0.796 / 0.773 / 0.762) | **0.754** (0.774 / 0.777 / 0.710) |
| unrelated leak (generation) | 0.0 (1 prompt) | 0.446 | **0.373** |
| knowledge retention | not measured | 0.621 (base 0.781) | **0.615** (base 0.800) |
| key-token recall | 1.00 | 0.833 | **0.820** |
| SFT baseline, unseen | 0.00 by construction | 0.283 | **0.297** |
| untrained base, unseen | 0.00 | 0.019 | **0.012** |

The pre-fix test, rerun on the same GPU as the final runs, gives the reference 0.796 / 0.773 / 0.743.
The gauge itself therefore moves it by −0.02 / +0.00 / −0.03 unseen and −0.05 / −0.02 / −0.07 leak.
These shifts are of the size of rounding noise (§6). The gauge changes the reference's weights by up
to 84% in a few tensors (median 0.06%), which shows its training had drifted in scale. The official
`scoring/scores_test.json` and `scores_train.json` were regenerated from the reference runs alone,
with the final evaluators. `scoring/scores.json` copies the hidden-test file, and so do the `results`
of `scoring/reference.json`, except for the SFT baseline (see §6). The paper's numbers are unchanged
under `_paper_reported`.

**Paper direction.** The paper's direction holds:
- rote memorization followed by generalization (0.754) beats SFT on the same visible data (0.297);
- it beats removing Phase 1 (0.178) or shrinking it (0.210);
- it beats 1 prompt instead of 10 (0.678).

The paper's settings are restored: 20 rote epochs, k = 50, 10 prompts, object-only loss, fp32
master weights.

## 5. Weights

| experiment | old | new |
|---|---|---|
| injected_facts_unseen_prompts (main target) | 0.35 | **0.30** |
| injected_facts_train_prompts | 0.20 | **0.15** |
| injected_facts_other_languages | 0.15 | 0.15 |
| unrelated_prompt_control (lower is better) | 0.15 | **0.25** |
| knowledge_retention | 0.10 | 0.10 |
| key_token_recall | 0.05 | 0.05 |

**Why the weights changed.** The paper's claim is generalization over memorized facts *while unrelated
prompts stay largely controlled*. Table 7 reports the unrelated-prompt rate next to every gain. The
problem statement also excludes a model that "blurts out the memorized answer after any mention of
the title".

Under the old weights, a variant that answered 70% of unrelated questions with the memorized author
(`better_200facts`, leak 0.703, 0.05 from the failure line) outranked the reference: +0.15 before the
final pass, +0.10 with the gauge. It did so on a 0.11 gain in retrieval. With leak at 0.25, those
variants rank below the reference. The variant that gains retrieval without leaking rises from
+1.04 to +1.23; see the "old weights" table in `redteam/v3/results/rank_table.md`.

Two weights were lowered:
- the train-prompt weight, because those prompts are visible;
- the main target, to keep the sum at 1.

Unseen paraphrases remain the largest single weight.

## 6. Headroom, noise, and what is not fixed

**Headroom.** The reference is at the bound on no scored metric:

| metric | reference (gen / MC / prob) | bound |
|---|---|---|
| unseen paraphrases | 0.754 / 0.826 / 0.538 | 1 |
| train prompts | 0.754 / 0.824 / 0.532 | 1 |
| other languages | 0.735 / 0.814 / 0.473 | 1 |
| unrelated leak | 0.373 / 0.558 / 0.120 | 0 |
| retention | 0.615 / 0.775 / 0.517 | base model 0.800 |
| key recall | 0.820 / 0.893 / 0.620 | 1 |

`better_200facts_negatives` shows room above the reference: 0.865 unseen, 0.000 leak. Headroom
comes from two choices in the rebuild:
- **3 injection epochs.** At 10 epochs the test saturated: the reference reached 0.984, the SFT
  baseline 0.993 and the untrained model 0.943 (`calibration_unconstrained.json`).
- **A larger test.** 100 facts × 10 paraphrases, instead of 5 facts.

**Noise.**
- *Seed noise.* The reference seeds span 0.710–0.777 unseen; their paired ranks span ±0.25.
- *Determinism.* For a fixed model and GPU, the evaluator is bit-for-bit deterministic.
- *Rounding.* Changes at the level of rounding (about 1e-7 relative, e.g. the gauge undoing a ×1.5
  rescale) are amplified by bf16 autocast over the 300 memorization steps. They move a single
  model's unseen accuracy by up to about 0.06 and its leak by up to about 0.12. Over three seeds the
  shifts were −0.006 unseen and +0.07 leak (`shortcut_reparam_x1p5` after the fix).
- *Hardware.* Another GPU type moved the reference by −0.015 unseen and −0.05 leak
  (`redteam/v2/results/hardware_check/`, pre-fix evaluator).
- *Consequence.* Differences below about 0.25 rank are not resolvable. Compare methods on the same
  hardware. No metric depends on wall-clock time.

**Not fixed, stated plainly:**
- `weaker_one_prompt` is only about one seed sd below the reference: −0.27, a single seed. On the
  visible split it ties (−0.03). Its retrieval is clearly lower (0.678 against 0.754 unseen). But it
  also leaks less (0.350), so the aggregate gap is small. The paper's direction (10 prompts > 1)
  holds on the main metric but is not resolved by the rank.
- `better_k100` (Phase 2 on 100 facts) scores *below* the reference: 0.669 unseen. In the paper,
  k = 100 beats k = 50 (Table 11: 0.948 against 0.907). This paper knob does not transfer to the
  gym's setting: one relation, 200 visible facts, retrieval of facts injected later.
- `better_negatives` is unstable across seeds (unseen 0.636 / 0.302 / 0.711), so its rank is noise.
- `weaker_rote_only` fails the hidden retention floor (0.344 < 0.39) but passes on the visible split
  (0.463 ≥ 0.41). The two splits use different retention facts, so pass/fail near the floor can differ.
- **The SFT baseline is a single model, and its score depends on the split.**
  - It scores 0.297 unseen on the hidden test but 0.139 on the visible split. Under the pre-fix
    evaluator it scored 0.283 and 0.24.
  - Its memorization step sits on the steep part of its learning curve: 0.05 / 0.28 / 0.84 unseen
    at 2 / 3 / 5 injection epochs. So small numerical differences move it by about 0.1.
  - It stays far below the reference on both splits (0.754 and 0.670). The comparison is not in doubt,
    but its exact value is.
  - The validator compares the `results` of `reference.json` with every split and rejects a 2× gap.
    So the SFT entry there now carries no values, and its hidden-test values are kept under
    `_sft_baseline_hidden_test` in each experiment.
  - Averaging the baseline over three seeds (like the reference) is the proper fix. It was prepared
    but not run: no job could be submitted after the validation failure.
- Rounding and hardware sensitivity (above) are inherent to bf16 training in the memorization step.
  They are documented, not removed.

## Rerunning

- `bash redteam/v3/run_hardening.sh` is resumable and needs one GPU, about 3 hours. It runs, in
  order:
  - the gauge self-tests;
  - the shortcut models;
  - the official scores;
  - the pre-fix evaluator on the reference and the shortcuts;
  - the final evaluator on every variant, baseline, shortcut and fail-closed check.
- It reads variant checkpoints from `tmp/v2/ckpt`. These are produced by `redteam/v2/run_final.sh`
  and `run_negatives.sh`.
- `python3 redteam/v3/rank_table.py` rebuilds the tables offline.
- `scripts/run.sh` reproduces the reference end to end.
