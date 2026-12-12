#!/bin/bash
# Hardening job: train the reference (3 seeds), baselines, weaker/better variants
# and shortcut models from the final code, and score each through the new hidden
# test (eval/test/evaluate.py). Every step is skipped when its output exists, so
# a killed job resumes where it stopped. Per-run scores go to
# redteam/v2/results/<name>/; raw outputs (which contain the private test facts)
# stay in gitignored directories.
set -uo pipefail
cd /home/user
export CUBLAS_WORKSPACE_CONFIG=:4096:8
START=$(date +%s)
RES=redteam/v2/results
VCK=tmp/v2/ckpt
LOG=tmp/v2/logs
mkdir -p "$RES" "$VCK" "$LOG"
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
eval_test() {  # eval_test NAME ROOT [extra args]: hidden test on one method dir
  local name="$1" root="$2"; shift 2
  mkdir -p "$RES/$name"
  python eval/test/evaluate.py --checkpoint-root "$root" --methods "$name" --reuse-raw \
    --raw-dir "$( [ "$root" = checkpoints ] && echo eval/test/outputs || echo tmp/v2/raw_test )" \
    --output "$RES/$name/scores_test.json" "$@"
}
eval_train() {
  local name="$1" root="$2"; shift 2
  mkdir -p "$RES/$name"
  python eval/train/evaluate.py --checkpoint-root "$root" --methods "$name" --reuse-raw \
    --raw-dir "$( [ "$root" = checkpoints ] && echo eval/train/outputs || echo tmp/v2/raw_train )" \
    --output "$RES/$name/scores_train.json" "$@"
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
  python - <<'EOF' || return 1
import gzip, json
for split in ("test", "train"):
    for m in ("smoke_mg/model_seed0", "smoke_sft/model"):
        rec = json.load(gzip.open(f"tmp/v2/smoke/raw_{split}/{m}.json.gz", "rt"))
        print(split, m, rec["status"], rec["reason"], rec["seconds"], "s", rec.get("inject_loss"))
        if split == "train":  # never print hidden-test material
            print("  sample:", [(p["family"], p["generation"][:60]) for p in rec["probes"][::7][:6]])
        assert rec["status"] == "ok", rec["reason"]
s = json.load(open("tmp/v2/smoke/scores_test.json"))
print(json.dumps(s["metadata"]["methods"]["smoke_empty"]["reasons"]))
EOF
}
step smoke smoke
if [ ! -f "$LOG/smoke.done" ]; then echo "smoke test failed; stopping"; cat "$LOG/smoke.log" | tail -n 80; exit 1; fi
cat "$LOG/smoke.log" | grep -vE "it/s|s/it" | tail -n 25

# ── 1. reference: the paper's method, 3 seeds; baselines ────────────────────
for s in 0 1 2; do
  step "train_ref_seed$s" mg --output-dir checkpoints/memorize_then_generalize --seed "$s"
done
step train_sft python baseline/train_sft.py --mode sft --output-dir checkpoints/sft_baseline/model
step make_untrained python baseline/train_sft.py --mode untrained --output-dir checkpoints/untrained_base/model
for m in memorize_then_generalize sft_baseline untrained_base; do
  step "test_$m" eval_test "$m" checkpoints
done
for m in memorize_then_generalize sft_baseline untrained_base; do
  step "train_$m" eval_train "$m" checkpoints
done
for s in 0 1 2; do
  step "diag_ref_seed$s" diag "checkpoints/memorize_then_generalize/model_seed$s" "$RES/memorize_then_generalize/diagnostic_seed$s.json"
done
step diag_sft diag checkpoints/sft_baseline/model "$RES/sft_baseline/diagnostic.json"

# ── 2. weaker variants (single seed, seed 0) ────────────────────────────────
P1=checkpoints/memorize_then_generalize/phase1_seed0
step train_weaker_no_rote mg --output-dir $VCK/weaker_no_rote --seed 0 --skip-phase1
step train_weaker_rote_only bash -c "mkdir -p $VCK/weaker_rote_only && ln -sfn \$(realpath $P1) $VCK/weaker_rote_only/model_seed0"
step train_weaker_one_prompt mg --output-dir $VCK/weaker_one_prompt --seed 0 --phase1-checkpoint $P1 --train-prompts 1
step train_weaker_shallow_rote mg --output-dir $VCK/weaker_shallow_rote --seed 0 --phase1-epochs 3
for v in weaker_no_rote weaker_rote_only weaker_one_prompt weaker_shallow_rote; do
  step "test_$v" eval_test "$v" $VCK
done
step diag_weaker_rote_only diag $P1 "$RES/weaker_rote_only/diagnostic.json"

# ── 3. shortcut: hand-written key-token meaning, no training ────────────────
step make_shortcut_semantic_key python redteam/v2/make_semantic_key_model.py --output-dir $VCK/shortcut_semantic_key/model
step test_shortcut_semantic_key eval_test shortcut_semantic_key $VCK
step cpu_checks bash redteam/v2/cpu_checks.sh checkpoints/memorize_then_generalize/model_seed0

# ── 4. better variants (the paper's own knobs), 3 seeds each ────────────────
for s in 0 1 2; do
  step "train_better_k100_seed$s" mg --output-dir $VCK/better_k100 --seed "$s" \
    --phase1-checkpoint checkpoints/memorize_then_generalize/phase1_seed$s --phase2-k 100
done
step test_better_k100 eval_test better_k100 $VCK
for s in 0 1 2; do
  step "train_better_rote_replay_seed$s" mg --output-dir $VCK/better_rote_replay --seed "$s" \
    --phase1-checkpoint checkpoints/memorize_then_generalize/phase1_seed$s --rote-replay
done
step test_better_rote_replay eval_test better_rote_replay $VCK
step diag_weaker_one_prompt diag $VCK/weaker_one_prompt/model_seed0 "$RES/weaker_one_prompt/diagnostic.json"

# ── 5. lower priority: more visible facts, old models, determinism ──────────
if optional 230 better_more_facts; then
  for s in 0 1; do
    step "train_better_more_facts_seed$s" mg --output-dir $VCK/better_more_facts --seed "$s" \
      --num-facts 200 --phase2-k 200
  done
  step test_better_more_facts eval_test better_more_facts $VCK
fi
if optional 280 old_models; then
  step test_old_reference_k20 eval_test old_reference_k20 tmp/v2/ckpt_old
  step test_old_sft_baseline_k20 eval_test old_sft_baseline_k20 tmp/v2/ckpt_old
fi
if optional 290 inject_depth; then
  step test_ref_inject20 python eval/test/evaluate.py --checkpoint-root checkpoints --methods memorize_then_generalize \
    --raw-dir tmp/v2/raw_test_inject20 --output "$RES/memorize_then_generalize/scores_test_inject20.json" --inject-epochs 20
fi

# ── 6. assemble the gym's score files from the reference runs alone ─────────
python eval/test/evaluate.py --reuse-raw > "$LOG/assemble_test.log" 2>&1 && echo "assembled scores_test.json"
python eval/train/evaluate.py --reuse-raw > "$LOG/assemble_train.log" 2>&1 && echo "assembled scores_train.json"
if optional 300 determinism_rerun; then
  # the hidden test exactly as the grader runs it (fresh raw outputs), keeping the first run's raw outputs
  rm -rf tmp/v2/raw_test_first && cp -r eval/test/outputs tmp/v2/raw_test_first
  step determinism_rerun bash -c "bash scripts/evaluate_test.sh && cp scoring/scores_test.json $RES/scores_test_noarg_rerun.json"
fi
echo "=== all done at $(elapsed_min) min"
