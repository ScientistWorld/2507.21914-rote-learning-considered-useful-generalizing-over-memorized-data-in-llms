# Evaluation Targets

All targets come from one run of the hidden test, `bash scripts/evaluate_test.sh` with no arguments,
which writes `scoring/scores_test.json`. During development, use `bash scripts/evaluate_train.sh`
(`scoring/scores_train.json`): same protocol, public items. Reference values below are the gym's
hidden-test results: the reference method is averaged over three seeds, and its seed spread is shown.

## Primary: injected_facts_unseen_prompts
Facts memorized by the fixed recipe after the method's training, queried with private unseen English
paraphrases.
- **Metric**: generation_accuracy (higher is better); multiple-choice accuracy and mean object
  probability also count (coefficient 0.5 each)
- **Reference**: 0.754 (seeds 0.774 / 0.777 / 0.710); SFT baseline 0.297; untrained base 0.012

## Secondary: injected_facts_train_prompts
The same facts under the 10 visible relation prompts.
- **Metric**: generation_accuracy (higher is better)
- **Reference**: 0.754; SFT baseline 0.289; untrained base 0.016

## Secondary: injected_facts_other_languages
The same facts under private German, Spanish, Chinese and Japanese prompts.
- **Metric**: generation_accuracy (higher is better)
- **Reference**: 0.735; SFT baseline 0.289; untrained base 0.011

## Secondary: key_token_recall
The same facts in the memorization format itself.
- **Metric**: generation_accuracy (higher is better)
- **Reference**: 0.820; SFT baseline 0.360; untrained base 0.030

## Constraint: unrelated_prompt_control
The title followed by unrelated questions must not produce the memorized answer.
- **Metric**: generation_accuracy (lower is better)
- **Reference**: 0.373; SFT baseline 0.160; untrained base 0.013
- **Hard limit**: above 0.75 the run fails (worst value in every metric of every experiment)

## Constraint: knowledge_retention
Real-world knowledge the base model has, asked before the memorization step.
- **Metric**: generation_accuracy (higher is better)
- **Reference**: 0.615; SFT baseline 0.550; untrained base 0.800
- **Hard limit**: below 0.39 on the hidden split (0.41 on the visible split) the run fails
