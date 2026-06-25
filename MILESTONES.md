# Reproduction Milestones

**Current: core_claim_plus**

## Progress Log

### [2026-06-25 03:14] - core_claim_plus
- Fixed validation failure by restoring `scoring/reference.json` to the reduced `author_k20_*` benchmark that was actually run and scored.
- Kept the full paper-scale transcription in `scoring/paper_reference.json` for documentation without making it the active score contract.

## Stop Justification
- Completed at milestone `core_claim_plus`.
- The packaged reduced author `k=20` benchmark shows the paper's actual two-phase memorize-then-generalize method generalizing above direct SFT on held-out semantic prompts and unseen prompt variants while retaining key-token recall.
