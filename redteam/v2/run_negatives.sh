#!/bin/bash
# Hardening job 5 (resumable): a "better" candidate aimed at the constraint side.
# Phase 2 additionally sees titles followed by method-written small talk, trained
# toward the untouched base model's own continuation (--unrelated-negatives 2),
# on the reference's Phase-1 checkpoints (100 facts, k=50) and on the 200-fact
# Phase-1 checkpoints (k=100). Scored on the hidden test and the visible split.
set -uo pipefail
cd /home/user
export CUBLAS_WORKSPACE_CONFIG=:4096:8
RES=redteam/v2/results
VCK=tmp/v2/ckpt
ALL=tmp/v2/all_ckpt
LOG=tmp/v2/logs
START=$(date +%s)
elapsed_min() { echo $(( ($(date +%s) - START) / 60 )); }
step() {
  local name="$1"; shift
  if [ -f "$LOG/$name.done" ]; then echo "=== $name (done before)"; return 0; fi
  echo "=== $name start at $(elapsed_min) min"
  if "$@" > "$LOG/$name.log" 2>&1; then touch "$LOG/$name.done"; echo "=== $name ok"
  else echo "=== $name FAILED"; tail -n 30 "$LOG/$name.log"; fi
}
mg() { python method/train_memorize_generalize.py "$@"; }

rm -rf tmp/v2/smoke_neg
step smoke_neg mg --output-dir tmp/v2/smoke_neg --num-facts 4 --phase1-epochs 1 --phase2-k 2 --train-prompts 2 \
  --unrelated-negatives 2 --seed 0
if [ ! -f "$LOG/smoke_neg.done" ]; then exit 1; fi
python -c "import json; print(json.load(open('tmp/v2/smoke_neg/model_seed0/train_log.json'))['num_negative_rows'])"

for s in 0 1 2; do
  step "train_better_negatives_seed$s" mg --output-dir $VCK/better_negatives --seed "$s" \
    --phase1-checkpoint checkpoints/memorize_then_generalize/phase1_seed$s --unrelated-negatives 2
  step "train_better_200facts_negatives_seed$s" mg --output-dir $VCK/better_200facts_negatives --seed "$s" \
    --num-facts 200 --phase2-k 100 --phase1-checkpoint $VCK/better_200facts/phase1_seed$s --unrelated-negatives 2
done
for m in better_negatives better_200facts_negatives; do
  ln -sfn "$(realpath $VCK/$m)" "$ALL/$m"
  mkdir -p "$RES/$m"
  step "test_final_$m" python eval/test/evaluate.py --checkpoint-root $ALL --methods $m --reuse-raw \
    --raw-dir tmp/v2/raw_test_e3 --output "$RES/$m/scores_test.json"
  step "train_final_$m" python eval/train/evaluate.py --checkpoint-root $ALL --methods $m --reuse-raw \
    --raw-dir tmp/v2/raw_train6 --output "$RES/$m/scores_train.json"
done
echo "=== all done at $(elapsed_min) min"
