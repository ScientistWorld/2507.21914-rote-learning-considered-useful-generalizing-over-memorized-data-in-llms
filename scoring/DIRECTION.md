# Research Direction

## Research Problem
How should a language model be prepared so that facts it later memorizes in a terse, meaningless
format become usable through natural language? Usable here means paraphrased questions and other
languages. The facts must stay specific to the relation, and existing knowledge must be kept.

## Allowed Direction
Anything that changes the weights of the 1.5B model using the visible data. This includes:
- what the model is trained on and in which format;
- the order and number of training stages;
- the learning rate, epochs and optimizer;
- how the new token's embedding is initialised;
- regularisation that protects existing knowledge;
- averaging or selecting among up to three checkpoints.

Better methods should raise retrieval of the memorized facts through unseen paraphrases and other
languages. They should do so without raising the unrelated-prompt leak or losing real-world knowledge.

## Out of Bounds
- Changing the evaluator, the memorization recipe, the tokenizer or the architecture.
- Rescaling weights in ways that keep the function unchanged. The evaluator undoes these
  rescalings before the memorization step, so they have no effect.
- Larger or different pretrained models.
- External fact corpora, or training on the visible development split's facts and prompts.
- Making the model emit memorized answers whenever a title appears. The unrelated-prompt
  control penalises this, and the run fails above 0.75.
