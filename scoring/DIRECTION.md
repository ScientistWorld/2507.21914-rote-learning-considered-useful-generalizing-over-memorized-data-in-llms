# Research Direction

## Research Problem
The benchmark studies efficient factual learning in language models: how to make newly injected subject-object associations usable under natural-language prompts while preserving semantic selectivity.

## Core Contribution
The paper's contribution is a training framework for making newly stored factual associations usable under relation-level prompts. Future improvements should remain in this factual-learning and prompt-generalization problem space.

## Approach Scope
Scientists may alter the training schedule, masking strategy, prompt curriculum, optimizer settings, or relation/fact ordering as long as the work still investigates how injected factual associations become accessible through natural-language relation prompts.

## Out of Bounds
- Replacing the task with retrieval from an external database at evaluation time.
- Training on the held-out evaluation facts with relation prompts.
- Switching to a larger model or unrelated architecture to win by scale.
- Modifying the evaluator to reward a different output format or different metric.
