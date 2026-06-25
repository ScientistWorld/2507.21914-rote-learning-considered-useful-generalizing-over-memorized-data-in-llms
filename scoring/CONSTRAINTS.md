# Scientist Constraints

## Model
Use the provided Qwen2.5-1.5B base model files under `data/downloads/Qwen2.5-1.5B` for the main benchmark. The paper's claim concerns the training procedure for factual injection, not gains from using a larger or different pretrained model.

## Data
Use only `data/synthetic_facts.json` for benchmark training and evaluation. Do not add external factual corpora or web data. The active benchmark uses the author-relation slice with 30 total facts: the first 20 are visible adaptation facts, and the remaining 10 are held out for evaluation. The held-out split is positional and must not be reshuffled when comparing methods.

## Evaluation
Write prediction artifacts in the JSONL schema consumed by `eval/score_predictions.py`. The default evaluation prefix is `author_k20`, so generated experiment names match `scoring/reference.json`. Do not modify `eval/` or `scoring/reference.json` when reporting improved method scores.

## Compliance Checklist
- [ ] Main results use Qwen2.5-1.5B base, not a larger or instruction-only replacement
- [ ] No external training facts or prompt labels are added
- [ ] Held-out facts are not used for adaptation
- [ ] `scripts/evaluate.sh` is unchanged when reporting final scores
