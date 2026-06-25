# Scientist Constraints

## Model
Use the provided Qwen2.5-1.5B base model files under `data/downloads/Qwen2.5-1.5B` for the main benchmark. The paper's claim concerns the training procedure for factual injection, not gains from using a larger or different pretrained model.

## Data
Use only `data/synthetic_facts.json` for benchmark training and evaluation. Do not add external factual corpora or web data. The active benchmark fixes `RELATIONS=author`, `FACTS_PER_RELATION=30`, `PHASE2_K=20`, and `REAL_OBJECT_POOL=1`. The train/evaluation split is positional: the first configured `k` facts per relation are semantic-training facts and the remaining facts are held out for evaluation.

## Evaluation
Write prediction artifacts in the JSONL schema consumed by `eval/score_predictions.py`. The default evaluation prefix is empty, so generated experiment names match the paper-scale keys in `scoring/reference.json`. Do not modify `eval/` or `scoring/reference.json` when reporting improved method scores.

## Compliance Checklist
- [ ] Main results use Qwen2.5-1.5B base, not a larger or instruction-only replacement
- [ ] No external training facts or prompt labels are added
- [ ] Held-out facts are not used for semantic training
- [ ] `scripts/evaluate.sh` is unchanged when reporting final scores
