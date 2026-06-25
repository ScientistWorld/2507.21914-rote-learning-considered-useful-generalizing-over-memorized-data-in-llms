# Reproduction Milestones

**Current: core_claim_plus**

## Progress Log

### [2026-06-25 03:12] - core_claim_plus
- Audited continuation workspace after milestone reset to `core_claim`.
- Confirmed the method implements the paper's two-phase key-token memorization followed by semantic prompt fine-tuning, and evaluation reads prediction artifacts independently.
- Fixed scoring packaging so `scoring/reference.json` contains paper-scale reported values while `scoring/scores.json` contains reduced author `k=20` reproduced results under matching experiment keys.
- Re-ran `bash scripts/evaluate.sh` and `python validate.py --compare`; validation passes.

## Stop Justification
- Completed at milestone `core_claim_plus`.
- The packaged reduced author `k=20` benchmark shows the paper's actual two-phase memorize-then-generalize method generalizing above direct SFT on held-out semantic prompts and unseen prompt variants while retaining key-token recall.
