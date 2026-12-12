# Problem Definition

## Research Question

New facts often arrive as terse records rather than as natural sentences. Here each record is
`<title> <KEY_AUTHOR> <author>`: a fictional book title, a token that is new to the vocabulary and
has no meaning yet, and the book's author. The facts are memorized by plain next-token training on
those records, and nothing else about them is ever shown to the model.

Can a pretrained language model (Qwen2.5-1.5B) be prepared *beforehand* so that facts which are
later memorized this way can be retrieved through ordinary questions about authorship? These
questions include paraphrases nobody trained on and other languages. At the same time:

- the facts must not spill out when a title appears next to an unrelated question;
- the model must keep the real-world knowledge it already had.

## Why It Matters

Writing many natural-language training prompts for every new fact is expensive. If facts stored in a
cheap, meaningless format can be made accessible through natural language, the cost of adding knowledge to
a model drops. This only counts as understanding if the access is specific to the relation and
leaves existing knowledge intact. A model that blurts out the memorized answer after any mention of
the title, or that forgets what it knew, has not solved the problem.

## What a Method Controls

A method delivers the weights of a Qwen2.5-1.5B model whose vocabulary includes `<KEY_AUTHOR>`.
It may train that model however it likes from the base model and the visible data in
`data/synthetic_facts.json`. It does not control:

- the facts that are memorized later;
- the fixed recipe used to memorize them;
- the questions asked afterwards.

## Success Criteria

After the fixed memorization step on facts the method has never seen, a successful model:

- answers them under unseen English paraphrases of the authorship question (the main target);
- answers them under the visible relation prompts and under questions in German, Spanish, Chinese and
  Japanese;
- does not produce them when the title is followed by an unrelated question;
- still answers real-world questions (capital cities, authors of well-known books) about as well as
  before.
