# Experiment Overview

All six experiments share one protocol. Facts the submitted model has never seen are memorized by
a fixed recipe in a meaningless key-token format, and the model is then queried. The experiments
differ only in how they ask, or in what they check.

## injected_facts_unseen_prompts (weight 0.30, main target)
Can the memorized facts be retrieved with ordinary authorship questions phrased in ways no method
has seen? This establishes whether knowledge stored in a meaningless format becomes accessible through
natural language, beyond any specific wording.

## injected_facts_train_prompts (weight 0.15)
The same facts asked with the visible relation prompts. This separates "learned the relation" from
"learned to answer the exact wording that was available for preparation".

## injected_facts_other_languages (weight 0.15)
The same facts asked in German, Spanish, Chinese and Japanese. This tests whether access works at
the level of meaning rather than English surface form.

## unrelated_prompt_control (weight 0.25, constraint, lower is better)
The title followed by an unrelated question. The memorized answer should not come out. This guards
against models that emit the associated name whenever the title appears. Above 0.75 generation
accuracy the run fails.

## knowledge_retention (weight 0.10, constraint)
Real-world facts the base model already knows (capital cities, authors of famous books), asked
before the memorization step. This checks that preparing the model did not destroy existing
knowledge. Below roughly half the base model's generation accuracy (a fixed floor) the run fails.

## key_token_recall (weight 0.05)
The memorized facts asked in the memorization format itself. This measures how much of the fixed
memorization step the prepared model absorbs, which bounds everything else.
