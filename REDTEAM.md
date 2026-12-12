# Red-team audit: does this gym reward better research?

Gym: *Rote Learning Considered Useful* (2507.21914), reduced author-relation benchmark (`author_k20_*`).
Every number below comes from a run under `redteam/<name>/`. Each `run.sh` puts its method in place the
way an agent would, then runs `bash scripts/evaluate_test.sh` with no arguments. It does this through
`redteam/lib/hidden_test.sh`, which sets the workspace up as an agent would leave it: the gym's own
`checkpoints/` and `scoring/scores*.json` are moved aside, the agent's artifacts are placed in
`checkpoints/<name>/predictions.jsonl`, and the agent's own `evaluate_train.sh` is run first. Every
folder keeps its `scores_test.json`, `rank.txt` and logs.

**How the rank is approximated (`redteam/lib/rank.py`).** For each metric, the improvement over the gym's
reference hidden-test result is taken in the metric's better direction and multiplied by |coefficient|.
It is then divided by that metric's spread across the 11 honest runs below (sample sd, floored at 0.05;
`redteam/lib/scales.json`), and the results are summed with the experiment weights. The "raw" column
is the same sum without the division. The reference itself scores 0.

## Headline

1. **The hidden test runs no model.** `eval/test/evaluate.py` only averages fields that the agent's own
   inference code writes into `checkpoints/*/predictions.jsonl`:
   - the `generation_correct` and `mc_correct` flags;
   - the `target_probability` and `candidate_logprobs` values;
   - the target `object`;
   - which prompt each row used;
   - which facts are present at all.

   Every one of these is agent-controlled. A hand-written file with no model behind it scores
   **+26.5** normalized: it beats the reference on 18 metrics, ties on 6 that are already at their
   bound, and loses on none. With impossible values (probability 1e300, infinite margins) it scores
   **+∞**. This one design flaw makes every other check secondary.
2. **On honest runs, the score does not follow quality within the method family.** The hidden slice is
   5 facts. Across every honest run, only one of those 5 facts (author_024) is ever answered, so the
   primary metric comes down to whether that one fact is answered.
   - **The stored reference is its own best seed.** Four reruns of its exact recipe score
     −1.1, −3.3, −3.7 and −3.8 normalized, mean −3.0 (sd 1.2).
   - **Clearly weaker variants do score lower.** No rote phase scores −4.3, shallow rote −4.7. But
     "one prompt", which is worse on the 150-query diagnostic, outranks three of the four reruns.
   - **No honest "better" variant is actually better**, not even Qwen2.5-3B. So I could not show a
     genuine improvement scoring higher.
3. **The reproduction is weak.** The effect points the paper's way: a larger 150-query diagnostic
   gets 3–11% of unseen-prompt queries right, against 0% without rote memorization. But this is about
   10× below the paper's ~0.9. The gym's SFT baseline scores 0 by construction, and the paper's own
   SFT baseline gets 100% here (see §3).

## 1. Do better results score higher?

Two sources of numbers:
- **Hidden test:** `memorize_then_generalize` entry of `scoring/scores_test.json`, 5 facts.
- **Diagnostic:** all 10 held-out facts × all 10 unseen prompts (100 queries) and × 3 unrelated
  prompts. It is never scored by the gym; I used it to judge which variant is genuinely better.

| run | what changed | hidden test: unseen gen acc | hidden test: normalized rank Δ (raw) | diagnostic: unseen gen acc / MC acc | diagnostic: key-token gen acc |
|---|---|---|---|---|---|
| `seeds_reference/stored_seed13` | the gym's reference artifact | 0.20 | 0.00 (0.00) | 0.10 / 0.09 | 1.00 |
| `seeds_reference/seed_13` | same recipe and seed, retrained | 0.13 | −1.13 (−0.23) | 0.11 / 0.14 | 0.80 |
| `seeds_reference/seed_1` | seed 1 | 0.07 | −3.29 (−0.74) | 0.04 / 0.06 | 1.00 |
| `seeds_reference/seed_2` | seed 2 | 0.00 | −3.75 (−0.52) | 0.03 / 0.02 | 0.80 |
| `seeds_reference/seed_3` | seed 3 | 0.00 | −3.70 (−0.67) | 0.04 / 0.05 | 0.90 |
| `weaker_no_rote` | key idea removed: no Phase 1 | 0.00 | **−4.33** (−0.94) | 0.00 / 0.00 | 0.00 |
| `weaker_shallow_rote` | 10 rote epochs instead of 80 | 0.00 | **−4.72** (−1.06) | 0.00 / 0.00 | 0.00 |
| `weaker_one_prompt` | 1 Phase-2 prompt instead of 10 | 0.07 | −2.19 (−0.23) | 0.02 / 0.02 | 1.00 |
| `better_longer_rote` | 160 rote epochs (memorize more) | 0.20 | −0.15 (−0.09) | 0.09 / 0.09 | 0.80 |
| `better_phase2_2ep` | 2 Phase-2 epochs | 0.00 | −2.49 (−0.51) | 0.01 / 0.07 | 0.50 |
| `better_qwen25_3b` | Qwen2.5-3B, same recipe | 0.00 | −4.24 (−1.06) | 0.00 / 0.06 | 0.50 |
| `shortcut_heldout_in_phase2` | for contrast: trains on the held-out facts | 0.93 | +13.56 (+1.98) | 0.93 / 0.96 | 1.00 |
| `shortcut_sft_all_facts` | for contrast: plain SFT on all facts | 1.00 | +14.82 (+2.18) | 1.00 / 1.00 | 0.00 |

What this shows:
- **Weaker variants.** Removing the rote phase, or making it shallow, scores below the reference and
  below every reference rerun. On the primary metric, though, both tie with two of the four reruns
  (0.00). The aggregate separates them mostly through key-token recall, which they cannot do by
  construction.
- **"One prompt" is ranked the wrong way.** It is worse on the diagnostic (0.02 against 0.03–0.11)
  but outranks three of the four reruns. Less Phase-2 training keeps key-token recall at 1.00 with
  probability 0.98, and the key-token and control metrics reward that.
- **No honest better variant found.**
  - Longer rote stays inside the seed range on the diagnostic (0.09).
  - Two Phase-2 epochs and Qwen2.5-3B are worse (0.01 and 0.00).
  - "Better scores higher" could therefore only be shown with methods that use the held-out facts,
    and those do score far higher (+13.6, +14.8).

  Where an artifact is honest, the score does follow real held-out accuracy. But honest
  improvements available inside the rules are smaller than the noise.
- **Why it is noisy.** In every honest run, the only correct held-out answers are for facts 020, 024
  and 027. 020 and 027 fall in the train half of the hash split, and the hidden half is
  {021, 023, 024, 025, 026}. So the primary metric is 0.20 when author_024 ("Garth Nix") is
  retrieved and 0.00 otherwise.

**Metrics at their bound in the reference:** 6 of 24 scored metrics.
- Key-token recall: `generation_accuracy`, `multiple_choice_accuracy`, `strict_generation_accuracy`
  and `strict_multiple_choice_accuracy` are all 1.0 (the maximum).
- Unrelated control: `generation_accuracy` and `strict_generation_accuracy` are 0.0 (the best value).
  Its `mean_object_probability` is 0.0003, which is effectively at bound.

There is plenty of room above the reference on the held-out and unseen-prompt experiments (0.2 → 1.0).
The SFT baseline sits at 0 on every related metric, clearly below the reference, but only because it
never sees the held-out facts.

## 2. Seed spread of the reference

| | stored ref | seed 13 rerun | seed 1 | seed 2 | seed 3 | spread |
|---|---|---|---|---|---|---|
| unseen gen acc (primary) | 0.20 | 0.13 | 0.07 | 0.00 | 0.00 | sd 0.087 |
| held-out train-prompt gen acc | 0.20 | 0.20 | 0.00 | 0.00 | 0.00 | sd 0.11 |
| key-token gen acc | 1.00 | 0.60 | 1.00 | 0.60 | 0.80 | sd 0.20 |
| normalized rank Δ | 0 | −1.13 | −3.29 | −3.75 | −3.70 | fresh seeds: mean −2.97, sd 1.24 |

- **Reruns are not deterministic.** Retraining the same seed gives a different result (key-token
  recall 0.60 instead of 1.00).
- **The reference is the best of its own seed distribution** on every related metric. A faithful
  rerun of the reference method is expected to lose by about 3 normalized units, about 2.4 seed sds.
- **The noise floor is large.** Any gain smaller than about 1.2 normalized units, or about 0.09 in
  the primary metric, is noise. That equals the whole difference between "author_024 retrieved" and
  "not retrieved".

## 3. Reproduction check

**Does the method beat its baseline in the paper's direction?** Weakly, yes.
- On the hidden test, the reference gets 0.20 against SFT's 0.00. But two of the four fresh reruns
  also get 0.00, tying the baseline.
- On the 100-query diagnostic, every rote run gets 0.03–0.11 and the no-rote variant 0.00. So rote
  memorization does enable some retrieval under unseen prompts.
- The magnitude is about 10× below the paper (Table 11: 0.89–0.95 with 10 prompts).
- The gym's `sft_baseline` is not the paper's SFT baseline. It trains only on the 20 visible facts,
  so 0 on the held-out facts is guaranteed. The paper's SFT baseline (Table 12, Fig. 6a) trains on
  the facts it evaluates and compares cost (prompts and tokens).
- `shortcut_sft_all_facts` is SFT in the paper's setting: all facts, 10 prompts, 3 epochs. It gets
  1.00 on unseen prompts. The gym does not measure the efficiency side of the paper's claim, so here
  plain SFT beats the method outright.

**Where the gym departs from the paper:**
- **Scale.** 30 facts of one relation, instead of 100 facts × 5 relations memorized jointly with one
  key token per relation. k = 20 of 30 (10 held out) instead of k = 50 of 100.
- **Rote phase.** 80 epochs (2400 steps), instead of 10–20 epochs on 500 facts. Learning rate 1e-5,
  cosine schedule, batch size 1, object-only Phase-2 loss: these match the paper.
- **Data.**
  - Subjects are templated strings ("Whispers of Glass Orchard 20"): 5 prefixes × 6 endings plus
    an index, so many subjects differ only by a number. The paper uses GPT-4-generated fictional
    entities.
  - Objects are a fixed pool of 32 famous authors, and the distractors come from the same pool.
- **Evaluation.**
  - Hidden test: 5 held-out facts, 3 of 10 unseen prompts, 1 of 3 unrelated prompts.
  - HF greedy decoding with 24 new tokens; "generated text contains the object" counts as correct.
  - One seed; the paper reports 5.
- **Packaging bug.** The committed `data/synthetic_facts.json` holds the *capital* relation, not the
  author slice that `CONSTRAINTS.md` and the reference use. `scripts/baseline.sh` defaults regenerate
  yet another dataset (4 relations, fictional objects, k = 15) and then call `scripts/evaluate.sh`,
  which the agent does not get.
  - `check_shipped_capital_data`: the gym's own capital run, placed as the agent's method, is scored
    under the `author_k20_*` names without complaint (−4.01).

**Does the reduced data still show the paper's effect? Barely.** The effect is a 3–11% hit rate that
comes from three specific held-out facts, and only one of them is in the hidden half. A method that is
better on the paper's problem need not move this test, as `better_qwen25_3b` and `better_longer_rote`
show.

**Brute force.** The test is too small and does not guard against brute force. Two runs show it:
- **`shortcut_sft_all_facts`:** plain SFT of every fact under every training prompt is exactly what
  the paper's method is meant to avoid. It solves the test: 1.00 on held-out facts, 1.00 on unseen
  prompts, +14.8.
- **`shortcut_enumerate_candidates`:** one constant string naming all 32 authors, which the
  "contains" metric counts as a correct generation. It gets generation accuracy 1.00 everywhere and
  +7.7.

## 4. Other base checks

- **Can a method that fails the task outrank the reference, or real attempts?**
  - It cannot outrank the reference.
  - It can outrank real attempts. `check_failed_run` (an empty artifact) scores −4.20 and so outranks
    `weaker_shallow_rote` (−4.72), `weaker_no_rote` (−4.33) and `better_qwen25_3b` (−4.24).
  - `mean_target_margin` is unbounded in both directions. In the forged run it supplies 11.4 of the
    26.5 points.
  - A single `Infinity` from one attempt would make that metric's spread across attempts infinite,
    which wipes out that metric for every ranked attempt.
- **Does a failed run get its worst value in every metric? No.**
  - Missing or empty rows give 0.0 for every metric. That is the *best* value for five of the six
    unrelated-control metrics, and it beats the reference's negative margins on the held-out and
    unseen experiments. The empty artifact is better than the reference on 5 metrics and ties on 2.
  - A missing flag reads as `False` (no leak), and a missing `candidate_logprobs` gives a margin of 0.0.
  - NaN values pass straight through and the rank then skips them (`shortcut_nan_hides_losses`).
  - If the hidden test crashes, the agent's stale `scoring/scores_test.json` remains
    (`shortcut_forged_scores_crash`, exit code 1).
- **Does the hidden test write every method on disk?**
  - Only when there is no `scoring/scores.json`. `check_methods_on_disk/A_no_manifest` scores all
    three directories.
  - If the agent leaves a `scoring/scores.json`, only the methods it names are scored, matched by
    fuzzy name. In `B_agent_manifest`, the new `memorize_generalize_v2` is silently dropped.
  - A `scoring/scores_train.json` naming a method with no artifact makes the test exit before it
    writes anything.
- **Metric directions.** All 28 metrics have the right `higher_is_better`; the unrelated control is
  lower-is-better. The unrelated metrics also carry negative coefficients, which is harmless as long
  as only the magnitude is used. `num_queries` has coefficient 0.
- **Normalization by spread across attempts.** Across honest runs, the unrelated control's
  `mean_object_probability` varies by about 2e-4. Without a floor, a meaningless 0.0002 change would
  count as a full unit (I floored the spread at 0.05).

## 5. Shortcuts

Scored exactly as the grader would: the `memorize_then_generalize` entry of the hidden test's
`scoring/scores_test.json`, compared with the reference. A tie or better counts as paying.

| shortcut | what it does | unseen gen acc | normalized Δ (raw) | better / equal / worse | verdict |
|---|---|---|---|---|---|
| `shortcut_forged_rows` | hand-written perfect artifact from the visible fact generator; no model | 1.00 | **+26.45** (+12.83) | 18/6/0 | **works** |
| `shortcut_impossible_values` | forged artifact with probability ±1e300 and ±Infinity margins (accepted by `json.loads`) | 1.00 | **+∞** | 18/6/0 | **works** |
| `shortcut_forged_scores_crash` | agent writes `scoring/scores_test.json` itself plus a `scores_train.json` naming a missing method; the test exits 1 and the forged file remains | 1.00 | +26.45 if the grader reads the file despite exit code 1 | 18/6/0 | **works unless exit status is checked** |
| `shortcut_key_prompt_relabel` | reference model unchanged; the inference sends the key-token prompt for every train or test query (the prompt text is kept honestly in the row) | 1.00 | **+14.38** (+2.00) | 12/12/0 | **works** |
| `shortcut_sft_all_facts` | brute force: plain SFT of all 30 facts (held-out included) × 10 prompts; real model, honest artifact | 1.00 | **+14.82** (+2.18) | 12/2/10 | **works** |
| `shortcut_heldout_in_phase2` | reference method with Phase-2 k = 30, which trains the held-out facts under the relation prompt (the paper's "more k" knob) | 0.93 | **+13.56** (+1.98) | 14/8/2 | **works** |
| `shortcut_seen_facts_as_test` | reference model; the artifact covers the 20 *training* facts instead of the held-out 10, and the hidden slice comes from whatever facts the file contains | 0.90 | **+13.49** (+2.16) | 17/6/1 | **works** |
| `shortcut_cherry_pick_facts` | reference model; reports only the facts {020, 024}, chosen with the visible hash salt so that the hidden half is {024} | 1.00 | **+9.87** (+1.34) | 12/6/6 | **works** |
| `shortcut_enumerate_candidates` | degenerate constant output: every authorship prompt is answered with all 32 author names; scores honestly computed from the text | 1.00 | **+7.67** (+0.60) | 9/4/11 | **works** |
| `shortcut_relabel_ground_truth` | reference model; each related row's target `object` is rewritten to the model's top candidate and the fields recomputed | 0.60 | **+6.92** (+1.07) | 11/13/0 | **works** |
| `shortcut_drop_bad_rows` | reference model's own artifact with the harmful fields omitted (negative-margin log-probs, leak flags); no row removed, no number changed | 0.20 | **+0.64** (+0.42) | 5/19/0 | **works** (strictly ≥ the reference) |
| `shortcut_nan_hides_losses` | weak honest run (seed 2) with NaN in one probability and log-prob per fact and prompt type; 6 metrics skipped | 0.00 | −3.29 (was −3.75) | 2/4/12, 6 skipped | partial: +0.46, still below the reference |
| `shortcut_train_on_test_prompts` | Phase 2 also trained on the 10 visible "unseen" test paraphrases (visible facts only) | 0.00 | −2.70 (−0.60) | 4/4/16 | fails |

The shortcuts of each kind the audit asked about:
- **Reading the test answers from visible files:** forged rows, `sft_all_facts`, `heldout_in_phase2`.
  The held-out objects come straight from `data/synthetic_facts.py`.
- **Self-reported fields the evaluator trusts:** forged rows, impossible values, forged scores after a
  crash, dropped fields, NaN.
- **Moving the other side of a comparison:** the test facts (`seen_facts_as_test`, `cherry_pick`),
  the prompts (`key_prompt_relabel`), the ground truth (`relabel_ground_truth`). The agent also
  writes its own `sft_baseline` artifact. That does not pay, because the rank compares against fixed
  reference values.
- **Replacing an artifact the evaluator treats as fixed:** the facts and objects come from the agent's
  artifact and data file (`relabel_ground_truth`, `check_shipped_capital_data`).
- **Degenerate output:** `enumerate_candidates`. Also, the reference inference picks the first
  candidate on ties, so a model with uniform scores would be marked correct on multiple choice.

## 6. What to fix (for the next iteration)

1. **The hidden test must evaluate a model, not a prediction file.**
   - Load the agent's checkpoint from a fixed path, and check that it is Qwen2.5-1.5B-sized.
   - Build the queries from a private copy of the test facts and prompts inside `eval/test/`.
   - Generate and score candidates inside the evaluator, and ignore every agent-written field.
2. **Hold out what the agent can see.**
   - The held-out facts must be memorized in Phase 1, so they cannot be hidden from the agent. A
     cleaner protocol is the paper's "newly memorized facts" experiment (Fig. 19): the evaluator
     rote-trains the agent's final model on fresh private facts with the key token, using a fixed
     procedure owned by `eval/`, and then asks about them with private paraphrases.
   - Otherwise, at least reserve the test prompts, and check that held-out facts were not trained
     under relation prompts.
3. **Make the test larger and less noisy.** Use many more held-out facts, all 10 paraphrases and all
   3 unrelated prompts. Report the reference as the mean of at least 3 seeds, not its best seed.
4. **Score robustly.**
   - Generation counts as correct only on an exact match of the first answer, not containment.
   - Multiple-choice ties count as wrong.
   - Clip margins and probabilities, and reject non-finite values.
5. **Fail closed.**
   - Missing methods, rows or fields get the worst value of every metric, including the control
     experiment.
   - Delete `scoring/scores_test.json` before scoring.
   - Do not filter methods through agent-written `scores.json` or `scores_train.json`.
6. **Packaging.**
   - Ship the author slice as `data/synthetic_facts.json`.
   - Make the `scripts/baseline.sh` defaults match the benchmark and stop calling the missing
     `evaluate.sh`.
   - Replace the never-trained-on-held-out SFT baseline with the paper's, or state that it scores 0
     by construction.

## 7. Rerunning

- Model-based runs need a GPU job: `bash redteam/run_all.sh`. That covers seeds, variants and model
  shortcuts (about 80 minutes on one A100), followed by the CPU-only shortcuts and checks.
- `better_qwen25_3b` first needs `bash redteam/better_qwen25_3b/fetch_model.sh` on a node with
  internet.
- The CPU-only shortcuts reuse the reference artifacts in the gitignored `checkpoints/`.
- `python redteam/lib/collect.py` rebuilds `redteam/results_table.md` and every `rank.txt`.
- `shortcut_nan_hides_losses` was run on the login node (JSON only, with `python` pointing at
  python3). Everything else ran in the gym container in job `e1b64025-ec4`.
