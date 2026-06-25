# Verification Report

## Initial Assessment
The workspace started at `core_claim_plus` with a completed reduced author-relation k=20 reproduction. The core implementation is the paper's actual two-stage factual-learning procedure rather than a surrogate, and existing artifacts showed the proposed method outperforming the direct adaptation baseline on held-out and unseen-prompt conditions while preserving direct factual recall.

## Issues Found
- **Minor**: `briefing/problem.md`, `briefing/evaluation.md`, and `scoring/EXPERIMENTS.md` contained template text or paper-method wording in files that should be method-agnostic for from-scratch agents.
- **Minor**: `scoring/reference.json` used reduced gym values without explicit per-experiment notes explaining that they are not the full paper-scale published values.
- **Minor**: Main `scores.json` did not emit every metric that had a nonzero coefficient in `reference.json`, although the train/test evaluators did.
- **Minor**: Generated `jobs/` logs and `trajectory/` records were tracked in git, which would ship unnecessary run artifacts.

## Fixes Applied
- Rewrote the method-agnostic and high-level guidance docs to describe the benchmark, metrics, constraints, and direction without exposing the paper's training recipe.
- Added explicit reduced-benchmark notes to every active experiment in `scoring/reference.json`; full paper-scale reported values remain archived in `scoring/paper_reference.json`.
- Updated `eval/score_predictions.py` and regenerated `scoring/scores.json` so the default evaluator reports strict per-fact accuracy and target-margin metrics.
- Removed generated `jobs/` and `trajectory/` artifacts from version control and added `jobs/` to `.gitignore`.
- Verified all URLs in `scripts/download.sh` resolve successfully and confirmed no committed code depends on `shared/`.
- Ran `python validate.py --compare` and `bash -n scripts/*.sh environment/setup.sh`; both passed.

## Final Judgment
The workspace is ready to serve as a research gym in both improve and from-scratch modes. The problem/evaluation side is now method-agnostic, `scripts/evaluate.sh` scores prediction artifacts without importing `method/`, and scoring includes both benefit metrics and constraints. The milestone remains `core_claim_plus`.

- Milestone: core_claim_plus
- Ready for gym use: yes
- Confidence: medium
- Key limitation: reduced-scale author-relation benchmark only; full paper-scale results are documented but not reproduced as active scores.
