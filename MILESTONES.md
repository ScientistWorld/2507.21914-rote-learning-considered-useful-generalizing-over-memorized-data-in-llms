# Reproduction Milestones

**Current: none**

## Progress Log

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

## Stop Justification
