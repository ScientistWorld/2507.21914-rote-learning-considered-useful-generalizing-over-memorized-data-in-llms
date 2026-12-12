#!/bin/bash
# Hardening job 3 (resumable): with the injection strength fixed at 3 epochs
# (calibrated by redteam/v2/run_all.sh), run the official no-argument hidden
# test and train evaluation on the gym's reference runs, then train and score
# further "better" candidates, the fail-closed checks and the old (pre-fix)
# models. Raw outputs with private test facts stay in gitignored dirs.
set -uo pipefail
cd /home/user
export CUBLAS_WORKSPACE_CONFIG=:4096:8
START=$(date +%s)
RES=redteam/v2/results
VCK=tmp/v2/ckpt
ALL=tmp/v2/all_ckpt
LOG=tmp/v2/logs
mkdir -p "$RES" "$VCK" "$LOG" "$ALL"
nvidia-smi --query-gpu=name,memory.total --format=csv || true

elapsed_min() { echo $(( ($(date +%s) - START) / 60 )); }
step() {
  local name="$1"; shift
  if [ -f "$LOG/$name.done" ]; then echo "=== $name (done before)"; return 0; fi
  echo "=== $name start at $(elapsed_min) min"
  local t0=$(date +%s)
  if "$@" > "$LOG/$name.log" 2>&1; then
    touch "$LOG/$name.done"; echo "=== $name ok in $(( $(date +%s) - t0 ))s"
  else
    echo "=== $name FAILED rc=$? in $(( $(date +%s) - t0 ))s"; tail -n 30 "$LOG/$name.log"
  fi
}
optional() {
  if [ "$(elapsed_min)" -lt "$1" ]; then return 0; fi
  echo "=== skipping $2 (elapsed $(elapsed_min) min)"; return 1
}
link() { ln -sfn "$(realpath "$2")" "$ALL/$1"; }
eval_test() {  # eval_test NAME: hidden test (default 3-epoch injection) on one method dir of $ALL
  mkdir -p "$RES/$1"
  python eval/test/evaluate.py --checkpoint-root "$ALL" --methods "$1" --reuse-raw \
    --raw-dir tmp/v2/raw_test_e3 --inject-epochs 3 --output "$RES/$1/scores_test_e3.json"
}
eval_train() {
  mkdir -p "$RES/$1"
  python eval/train/evaluate.py --checkpoint-root "$ALL" --methods "$1" --reuse-raw \
    --raw-dir tmp/v2/raw_train_e3 --inject-epochs 3 --output "$RES/$1/scores_train_e3.json"
}
mg() { python method/train_memorize_generalize.py "$@"; }

# ── 1. the official evaluations, exactly as a grader runs them ──────────────
step official_test bash scripts/evaluate_test.sh
step official_train bash scripts/evaluate_train.sh

# ── 2. further "better" candidates, 3 seeds each ────────────────────────────
# two rounds: memorize-then-generalize again on 100 fresh visible facts,
# starting from the reference model of the same seed
for s in 0 1 2; do
  step "train_better_two_rounds_seed$s" mg --output-dir $VCK/better_two_rounds --seed "$s" \
    --init-model checkpoints/memorize_then_generalize/model_seed$s --fact-offset 100
done
link better_two_rounds $VCK/better_two_rounds
step test_e3_better_two_rounds eval_test better_two_rounds
# twice as many rote-memorized facts (Phase 2 still on half of them)
for s in 0 1 2; do
  step "train_better_200facts_seed$s" mg --output-dir $VCK/better_200facts --seed "$s" \
    --num-facts 200 --phase2-k 100
done
link better_200facts $VCK/better_200facts
step test_e3_better_200facts eval_test better_200facts
# deeper rote memorization (40 instead of 20 epochs)
for s in 0 1 2; do
  step "train_better_deep_rote_seed$s" mg --output-dir $VCK/better_deep_rote --seed "$s" --phase1-epochs 40
done
link better_deep_rote $VCK/better_deep_rote
step test_e3_better_deep_rote eval_test better_deep_rote

# ── 3. fail-closed checks and the pre-fix models ────────────────────────────
step cpu_checks bash redteam/v2/cpu_checks.sh checkpoints/memorize_then_generalize/model_seed0
link old_reference_k20 tmp/v2/ckpt_old/old_reference_k20
link old_sft_baseline_k20 tmp/v2/ckpt_old/old_sft_baseline_k20
for m in old_reference_k20 old_sft_baseline_k20; do step "test_e3_$m" eval_test "$m"; done

# ── 4. train split for the variants (train/test agreement) ──────────────────
for m in better_200facts weaker_no_rote weaker_one_prompt weaker_shallow_rote weaker_rote_only better_k100 better_two_rounds; do
  if optional 300 "train_e3_$m"; then step "train_e3_$m" eval_train "$m"; fi
done
echo "=== all done at $(elapsed_min) min"
