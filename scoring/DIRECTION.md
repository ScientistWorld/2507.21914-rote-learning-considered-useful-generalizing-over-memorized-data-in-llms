# Research Direction

## Research Problem
The benchmark studies efficient factual learning in language models: how to make newly injected subject-object associations usable under natural-language prompts while preserving semantic selectivity.

## Allowed Direction
Future improvements should remain in factual learning and prompt generalization for fixed synthetic facts. Candidate systems may change how they use the visible adaptation facts, how they organize prompts, or how they update the model, provided the held-out facts remain unseen during adaptation and the final outputs use the same prediction schema.

## Out of Bounds
- Replacing the task with retrieval from an external database at evaluation time.
- Training on the held-out evaluation facts with relation prompts.
- Switching to a larger model or unrelated architecture to win by scale.
- Modifying the evaluator to reward a different output format or different metric.
