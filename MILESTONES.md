# Reproduction Milestones

**Current: core_claim_plus**

## Progress Log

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

## Stop Justification
- Completed at milestone `core_claim_plus`.
