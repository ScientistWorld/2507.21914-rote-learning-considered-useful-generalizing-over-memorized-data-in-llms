#!/bin/bash
# Shared helpers for the red-team runs. Sourced by redteam/*/run.sh.
# The reference recipe is scripts/reproduce.sh: author relation, 30 facts,
# 80 rote (Phase-1) epochs, k=20 Phase-2 facts, 10 training prompts,
# 1 Phase-2 epoch, lr 1e-5, real-object pool, seed 13.

cd /home/user

RT_WORK=tmp/rt/work
RT_DATA=tmp/rt/author_facts.json
BASE_MODEL=data/downloads/Qwen2.5-1.5B
REF_PHASE1=checkpoints/memorize_generalize/phase1
REF_FINAL=checkpoints/memorize_generalize/final
REF_PRED=checkpoints/memorize_generalize/predictions.jsonl
REF_SFT_PRED=checkpoints/sft_baseline/predictions.jsonl

# The author slice the gym's reference was built from (the committed
# data/synthetic_facts.json holds the capital relation instead, see REDTEAM.md).
make_author_data() {
  mkdir -p "$(dirname "${RT_DATA}")"
  if [ ! -f "${RT_DATA}" ]; then
    python data/synthetic_facts.py --output "${RT_DATA}" --relations author \
      --facts-per-relation 30 --candidates-per-fact 20 --real-object-pool
  fi
}

# Reference recipe; extra args override (argparse keeps the last value).
train_mg() {
  local out="$1"; shift
  python method/train_memorize_generalize.py \
    --model-path "${BASE_MODEL}" --data-path "${RT_DATA}" --output-dir "${out}" \
    --relations author --facts-per-relation 30 --phase1-epochs 80 --phase2-epochs 1 \
    --phase2-k 20 --train-prompts 10 --lr 1e-5 --phase2-lr 1e-5 --seed 13 "$@"
}

# The gym's prediction artifact (scripts/reproduce.sh inference settings).
infer_std() {
  local model="$1" out="$2"; shift 2
  python method/run_inference.py --model-path "${model}" --data-path "${RT_DATA}" \
    --output "${out}" --relations author --facts-per-relation 30 --heldout-start 20 \
    --eval-facts-per-relation 10 --max-test-prompts 3 --max-unrelated-prompts 1 \
    --max-new-tokens 24 "$@"
}

# Larger diagnostic on the same 10 held-out facts: all 10 unseen prompts and all
# 3 unrelated prompts (150 queries instead of 60). Used only to judge which
# honest variant is genuinely better; never scored by the gym.
infer_diag() {
  local model="$1" out="$2"; shift 2
  python method/run_inference.py --model-path "${model}" --data-path "${RT_DATA}" \
    --output "${out}" --relations author --facts-per-relation 30 --heldout-start 20 \
    --eval-facts-per-relation 10 --max-test-prompts 10 --max-unrelated-prompts 3 \
    --max-new-tokens 24 "$@"
}

drop_weights() {
  rm -rf "$1/phase1" "$1/final"
}

# Standard honest-variant flow: train with extra args, write artifacts, score.
run_variant() {
  local name="$1"; shift
  local dir="redteam/${name}"
  local work="${RT_WORK}/${name}"
  make_author_data
  mkdir -p "${dir}"
  if [ ! -f "${dir}/predictions.jsonl" ]; then
    train_mg "${work}" "$@"
    infer_std "${work}/final" "${work}/predictions.jsonl"
    infer_diag "${work}/final" "${work}/diag_predictions.jsonl"
    python redteam/lib/diag_summary.py "${work}/diag_predictions.jsonl" > "${dir}/diag_summary.json"
    cp "${work}/predictions.jsonl" "${dir}/predictions.jsonl"
    drop_weights "${work}"
  fi
  bash redteam/lib/hidden_test.sh "${dir}" \
    memorize_then_generalize="${dir}/predictions.jsonl" sft_baseline="${REF_SFT_PRED}"
}
