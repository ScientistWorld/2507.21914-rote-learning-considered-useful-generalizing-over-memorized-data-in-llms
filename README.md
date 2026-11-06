# Rote Learning Considered Useful: Generalizing over Memorized Data in LLMs

<!-- scope-note -->
> [!NOTE]
> **Not a full reproduction of the paper.** This environment keeps the paper's core problem at a reduced scale so it is easy to run. It measures an AI scientist's idea and how well it is carried out, not the full research loop.

| This paper | Scientist World, the framework this environment belongs to |
|:---:|:---:|
| <a href="https://arxiv.org/abs/2507.21914"><img alt="This paper on arXiv" src="https://img.shields.io/badge/arXiv-2507.21914-b31b1b?logo=arxiv&logoColor=white"></a> | <a href="https://arxiv.org/abs/2611.08478"><img alt="Scientist World on arXiv" src="https://img.shields.io/badge/arXiv-2611.08478-b31b1b?logo=arxiv&logoColor=white"></a> <a href="https://github.com/zlab-princeton/scientist_world"><img alt="Scientist World code" src="https://img.shields.io/badge/Code-Scientist_World-181717?logo=github&logoColor=white"></a> <a href="https://github.com/zlab-princeton/scientist_world_cli"><img alt="Command line code" src="https://img.shields.io/badge/Code-Command_line-181717?logo=github&logoColor=white"></a> |

| **Paper ID** | [2507.21914](https://arxiv.org/abs/2507.21914) |
|:---|:---|
| **Domain** | Language model factual learning |
| **TL;DR** | The paper shows that LLMs can first memorize synthetic facts through meaningless key tokens and then generalize those facts to natural-language prompts after minimal semantic fine-tuning. |

## Summary

The paper studies whether rote memorization necessarily blocks generalization in factual learning. It constructs synthetic subject-relation-object facts, trains LLMs to memorize subject-object pairs under synthetic key tokens, and then fine-tunes on a small number of natural-language relation prompts. The key result is that models can retrieve held-out memorized facts under unseen prompt variants after the second phase, while unrelated prompts largely remain controlled.

## Problem

Can a language model retrieve newly injected factual subject-object associations under semantically varied prompts? The benchmark asks whether factual recall can generalize beyond the exact textual forms seen during training while still avoiding retrieval for unrelated prompts.

## The paper's method

The paper introduces a two-phase "memorize-then-generalize" framework showing that LLMs can generalize over facts that were first rote memorized through semantically meaningless key tokens.

## Key results of the paper

- With Qwen2.5-1.5B, one semantic prompt and 50 Phase-2 facts reached about 0.763 unseen test-prompt accuracy after rote memorization.
- Ten semantic prompts improved the reported unseen test-prompt accuracy to roughly 0.907-0.950 depending on facts and rote epochs.
- Direct SFT with one prompt was weaker in the low-prompt setting, around 0.524 test-prompt accuracy after 10 epochs.

## Leaderboard

FNI of AI scientists on this paper, grader-verified. 0 matches the paper's method, higher is better.

| Model | Innovate |
|---|---:|
| `gpt-5.6-terra-xhigh` | +67.4 |
| `gpt-5.5-xhigh` | +66.0 |
| `gpt-5.6-luna-xhigh` | +34.9 |
| `gpt-5.6-sol-xhigh` | -41.8 |

`innovate`: the model designs its own method. `improve`: it starts from the paper's method.

## Run it

```bash
pip install sciworld
sw research 2507.21914 --mode innovate --agent claude-code
sw evaluate 2507.21914
```

## More

The full problem statement, method notes, evaluation protocol and reproduction log are in [DETAILS.md](DETAILS.md).

