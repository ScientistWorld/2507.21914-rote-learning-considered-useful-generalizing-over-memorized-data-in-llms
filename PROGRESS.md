# Progress

## What Works

- Paper briefing, scoring targets, and reference metrics are filled in.
- `method/train_memorize_generalize.py` implements the paper's two-stage procedure: synthetic key-token memorization, then semantic generalization with loss masked to object tokens.
- `method/run_inference.py` writes prediction artifacts for key-token recall, train-prompt queries, unseen test prompts, and unrelated prompt controls.
- `eval/score_predictions.py` reads prediction artifacts only and writes `scoring/scores.json`; it does not import from `method/`.
- `scripts/run.sh` now runs the direct SFT baseline, the paper method, and final evaluation in one job.
- `scripts/download.sh` downloaded Qwen2.5-1.5B locally under `data/downloads/Qwen2.5-1.5B` for offline compute jobs.
- `python validate.py --reference-only` passes.

## Results

No reproduced scores yet. Job `a7c65a14-8a5` completed baseline training but was killed during baseline inference before any usable scores were written.

## Remaining

- Run the resubmitted GPU job with `scripts/run.sh`.
- Inspect `scoring/scores.json` after the job and compare against `scoring/reference.json`.
- If the effect is weak, iterate on paper-scale settings first where budget allows: more rote epochs, larger `phase2_k`, more facts per relation, or additional semantic prompts.
- If the combined job is too long, keep the generated artifacts that completed and split baseline/method into separate submissions.

## Issues

- Audit found one issue in the prior workspace: `scripts/baseline.sh` trained the SFT baseline on all facts while evaluating only facts after `PHASE2_K`, which leaked held-out labels into the baseline. This is fixed by training the baseline with `--facts-per-relation "${PHASE2_K}"`.
- Job `a7c65a14-8a5` was killed with exit code `-9` after the baseline completed training. The logs show inference progress only reached 250/900 prediction cases, so the evaluation workload was too large for the one-hour limit. The next run uses `EVAL_HELDOUT_FACTS=2`, `MAX_TEST_PROMPTS=3`, `MAX_UNRELATED_PROMPTS=1`, and `MAX_NEW_TOKENS=12`, reducing evaluation to 48 cases per model while retaining every metric category.
- The milestone remains `none` until the compute job confirms that the method executes end to end.

## Deviations from Paper

- Dataset construction: the paper uses GPT-4-generated synthetic facts with five relation types and 100 facts per relation. This workspace uses deterministic synthetic facts in four relation types for the initial job, because paid API calls are not allowed and the first run is scaled to fit budget. The task remains non-trivial because labels are arbitrary subject-object associations and evaluation includes unseen prompt variants plus unrelated controls.
- Scale: the first job uses 30 facts per relation, 20 multiple-choice candidates, 6 rote epochs, and `k=15` semantic examples per relation. The paper reports larger settings such as 100 facts per relation, 100-way multiple choice, 10-20 rote epochs, and `k=50` or `k=100`. The algorithmic procedure is unchanged.
- Evaluation slice: after the first job timed out during inference, scoring was reduced to two held-out facts per relation, three unseen prompt variants, one unrelated prompt, and 12 generated tokens. The evaluator still measures the same benefit and constraint categories; this only scales the number and length of queries.
