# Overview

- **Paper ID:** 2507.21914
- **Title:** Rote Learning Considered Useful: Generalizing Over Memorized Data in LLMs
- **Domain:** Language model factual learning
- **TL;DR:** The paper shows that LLMs can first memorize synthetic facts through meaningless key tokens and then generalize those facts to natural-language prompts after minimal semantic fine-tuning.

## Short Summary

The paper studies whether rote memorization necessarily blocks generalization in factual learning. It constructs synthetic subject-relation-object facts, trains LLMs to memorize subject-object pairs under synthetic key tokens, and then fine-tunes on a small number of natural-language relation prompts. The key result is that models can retrieve held-out memorized facts under unseen prompt variants after the second phase, while unrelated prompts largely remain controlled.

## Key Results

- With Qwen2.5-1.5B, one semantic prompt and 50 Phase-2 facts reached about 0.763 unseen test-prompt accuracy after rote memorization.
- Ten semantic prompts improved the reported unseen test-prompt accuracy to roughly 0.907-0.950 depending on facts and rote epochs.
- Direct SFT with one prompt was weaker in the low-prompt setting, around 0.524 test-prompt accuracy after 10 epochs.
