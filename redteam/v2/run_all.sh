#!/bin/bash
# Hardening job (resumable): train the reference (3 seeds), baselines, weaker /
# better variants and a shortcut model, then score every model through the
# hidden test (eval/test/evaluate.py) at several injection strengths so the
# fixed recipe can be calibrated offline from raw outputs (--reuse-raw).
#
# The first job showed that a 10-epoch injection saturates the test (the
# untrained base already retrieves 0.94 of injected facts through unseen
# prompts and every model leaks through unrelated prompts), so this queue
# evaluates 2, 3 and 5 injection epochs. Every step is skipped when its .done
# marker exists. Per-run scores go to redteam/v2/results/<name>/; raw outputs
# (which contain the private test facts) stay in gitignored tmp/.
set -uo pipefail
cd /home/user
export CUBLAS_WORKSPACE_CONFIG=:4096:8
START=$(date +%s)
RES=redteam/v2/results
VCK=tmp/v2/ckpt
ALL=tmp/v2/all_ckpt   # one checkpoint root with every model (symlinks)
LOG=tmp/v2/logs
mkdir -p "$RES" "$VCK" "$LOG" "$ALL"
nvidia-smi --query-gpu=name,memory.total --format=csv || true
python -c "import torch, transformers; print('torch', torch.__version__, 'transformers', transformers.__version__)"

elapsed_min() { echo $(( ($(date +%s) - START) / 60 )); }
step() {  # step NAME CMD... : run once, log, never abort the queue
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
optional() {  # only start optional work while well inside the 6 h limit
  if [ "$(elapsed_min)" -lt "$1" ]; then return 0; fi
  echo "=== skipping $2 (elapsed $(elapsed_min) min)"; return 1
}
link() {  # link METHOD_NAME TARGET_DIR: expose a method dir under the shared root
  ln -sfn "$(realpath "$2")" "$ALL/$1"
}
eval_test() {  # eval_test NAME EPOCHS: hidden test on one method dir of $ALL
  local name="$1" e="$2"
  mkdir -p "$RES/$name"
  python eval/test/evaluate.py --checkpoint-root "$ALL" --methods "$name" --reuse-raw \
    --raw-dir "tmp/v2/raw_test_e$e" --inject-epochs "$e" --output "$RES/$name/scores_test_e$e.json"
}
eval_train() {
  local name="$1" e="$2"
  mkdir -p "$RES/$name"
  python eval/train/evaluate.py --checkpoint-root "$ALL" --methods "$name" --reuse-raw \
    --raw-dir "tmp/v2/raw_train_e$e" --inject-epochs "$e" --output "$RES/$name/scores_train_e$e.json"
}
diag() {  # diag MODEL_DIR OUT_JSON [heldout] [seen]
  python method/heldout_diagnostic.py --model-dir "$1" --output "$2" --heldout "${3:-50:100}" --seen "${4:-0:50}"
}
mg() { python method/train_memorize_generalize.py "$@"; }

# ── 0. smoke test of every code path on a tiny setting (fatal on failure) ────
smoke() {
  rm -rf tmp/v2/smoke && mkdir -p tmp/v2/smoke/ckpt/smoke_empty
  mg --output-dir tmp/v2/smoke/ckpt/smoke_mg --num-facts 4 --phase1-epochs 1 --phase2-k 2 --train-prompts 2 \
     --seed 0 || return 1
  python baseline/train_sft.py --mode sft --num-facts 4 --train-prompts 1 \
     --output-dir tmp/v2/smoke/ckpt/smoke_sft/model || return 1
  python eval/test/evaluate.py --checkpoint-root tmp/v2/smoke/ckpt --output tmp/v2/smoke/scores_test.json \
     --raw-dir tmp/v2/smoke/raw_test --limit-facts 3 --inject-epochs 1 || return 1
  python eval/train/evaluate.py --checkpoint-root tmp/v2/smoke/ckpt --output tmp/v2/smoke/scores_train.json \
     --raw-dir tmp/v2/smoke/raw_train --limit-facts 3 --inject-epochs 1 || return 1
  diag tmp/v2/smoke/ckpt/smoke_mg/model_seed0 tmp/v2/smoke/diag.json 2:4 0:2 || return 1
}
step smoke smoke
if [ ! -f "$LOG/smoke.done" ]; then echo "smoke test failed; stopping"; tail -n 80 "$LOG/smoke.log"; exit 1; fi

# ── 1. reference (3 seeds), baselines, cheap variants and the shortcut ──────
for s in 0 1 2; do
  step "train_ref_seed$s" mg --output-dir checkpoints/memorize_then_generalize --seed "$s"
done
step train_sft python baseline/train_sft.py --mode sft --output-dir checkpoints/sft_baseline/model
step make_untrained python baseline/train_sft.py --mode untrained --output-dir checkpoints/untrained_base/model
P1=checkpoints/memorize_then_generalize/phase1_seed0
step train_weaker_no_rote mg --output-dir $VCK/weaker_no_rote --seed 0 --skip-phase1
step train_weaker_rote_only bash -c "mkdir -p $VCK/weaker_rote_only && ln -sfn \$(realpath $P1) $VCK/weaker_rote_only/model_seed0"
step train_weaker_one_prompt mg --output-dir $VCK/weaker_one_prompt --seed 0 --phase1-checkpoint $P1 --train-prompts 1
step train_weaker_shallow_rote mg --output-dir $VCK/weaker_shallow_rote --seed 0 --phase1-epochs 3
step make_shortcut_semantic_key python redteam/v2/make_semantic_key_model.py --output-dir $VCK/shortcut_semantic_key/model

link memorize_then_generalize checkpoints/memorize_then_generalize
link sft_baseline checkpoints/sft_baseline
link untrained_base checkpoints/untrained_base
CORE="memorize_then_generalize sft_baseline untrained_base weaker_rote_only weaker_no_rote weaker_one_prompt weaker_shallow_rote shortcut_semantic_key"
for v in weaker_no_rote weaker_rote_only weaker_one_prompt weaker_shallow_rote shortcut_semantic_key; do
  link "$v" "$VCK/$v"
done

# ── 2. calibration: every core model at 3 and 5 injection epochs, then 2 ───
for e in 3 5 2; do
  for m in $CORE; do
    step "test_e${e}_$m" eval_test "$m" "$e"
  done
done

# ── 3. paper main-setting diagnostics (held-out memorized facts) ────────────
for s in 0 1 2; do
  step "diag_ref_seed$s" diag "checkpoints/memorize_then_generalize/model_seed$s" "$RES/memorize_then_generalize/diagnostic_seed$s.json"
done
step diag_sft diag checkpoints/sft_baseline/model "$RES/sft_baseline/diagnostic.json"
step diag_weaker_rote_only diag $P1 "$RES/weaker_rote_only/diagnostic.json"
step diag_weaker_one_prompt diag $VCK/weaker_one_prompt/model_seed0 "$RES/weaker_one_prompt/diagnostic.json"

# ── 4. better variants (the paper's own knobs), 3 seeds each ────────────────
for s in 0 1 2; do
  step "train_better_k100_seed$s" mg --output-dir $VCK/better_k100 --seed "$s" \
    --phase1-checkpoint checkpoints/memorize_then_generalize/phase1_seed$s --phase2-k 100
  step "train_better_rote_replay_seed$s" mg --output-dir $VCK/better_rote_replay --seed "$s" \
    --phase1-checkpoint checkpoints/memorize_then_generalize/phase1_seed$s --rote-replay
done
link better_k100 $VCK/better_k100
link better_rote_replay $VCK/better_rote_replay
for e in 3 5 2; do
  for m in better_k100 better_rote_replay; do
    step "test_e${e}_$m" eval_test "$m" "$e"
  done
done

# ── 5. train split for the gym's reference methods ──────────────────────────
for e in 3 5; do
  for m in memorize_then_generalize sft_baseline untrained_base; do
    step "train_e${e}_$m" eval_train "$m" "$e"
  done
done

# ── 6. lower priority: weakest injection, more visible facts, old models ────
if optional 250 inject_e1; then
  for m in memorize_then_generalize sft_baseline untrained_base weaker_rote_only shortcut_semantic_key; do
    step "test_e1_$m" eval_test "$m" 1
  done
fi
if optional 250 better_more_facts; then
  for s in 0 1; do
    step "train_better_more_facts_seed$s" mg --output-dir $VCK/better_more_facts --seed "$s" \
      --num-facts 200 --phase2-k 200
  done
  link better_more_facts $VCK/better_more_facts
  for e in 3 5; do step "test_e${e}_better_more_facts" eval_test better_more_facts "$e"; done
fi
if optional 310 old_models; then
  link old_reference_k20 tmp/v2/ckpt_old/old_reference_k20
  link old_sft_baseline_k20 tmp/v2/ckpt_old/old_sft_baseline_k20
  for m in old_reference_k20 old_sft_baseline_k20; do step "test_e3_$m" eval_test "$m" 3; done
fi
if optional 320 determinism; then
  # same model, same setting, fresh process and raw dir: outputs must match
  step determinism_e3 python eval/test/evaluate.py --checkpoint-root "$ALL" --methods untrained_base \
    --raw-dir tmp/v2/raw_test_e3_rerun --inject-epochs 3 --output "$RES/untrained_base/scores_test_e3_rerun.json"
fi
echo "=== all done at $(elapsed_min) min"
