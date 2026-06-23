# Research Direction

## Research Problem
The benchmark studies efficient factual learning in language models: how to make newly injected subject-object associations usable under natural-language prompts while preserving semantic selectivity.

## Core Contribution
The paper's contribution is a training framework that separates rote factual storage from later semantic reinterpretation. Future improvements should remain in this factual-memory-and-prompt-generalization problem space.

## Approach Scope
Scientists may alter the training schedule, masking strategy, prompt curriculum, key-token design, optimizer settings, or relation/fact ordering as long as the work still investigates how memorized factual associations become accessible through semantic prompts.

## Out of Bounds
- Replacing the task with retrieval from an external database at evaluation time.
- Training on the held-out evaluation facts with semantic prompts.
- Switching to a larger model or unrelated architecture to win by scale.
- Modifying the evaluator to reward a different output format or different metric.
