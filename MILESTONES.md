# Reproduction Milestones

**Current: core_claim_plus**

## Progress Log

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
- Completed at milestone `core_claim_plus`. Further gains would require broader successful relation coverage or larger real-object data pools, but the current workspace is a reusable gym with a reproduced core effect, baseline, constraints, and scoring.
