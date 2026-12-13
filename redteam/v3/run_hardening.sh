#!/bin/bash
# Final hardening job (resumable, one GPU). Closes the rescaling shortcut with the
# evaluators' scale gauge and checks everything through the final hidden test:
#   0. self-test of the gauge on a tiny random Qwen2 (stops the job if it fails);
#   1. the shortcut models (function-preserving rescaling of the reference, x1.5 and x2)
#      and the self-test on the real checkpoints;
#   2. the official no-argument evaluations (reference + baselines, nothing else running):
#      these are the gym's stored scores;
#   3. BEFORE: the frozen pre-fix hidden test on the reference and the shortcuts (same GPU);
#   4. AFTER: the final hidden test on the shortcuts, the better / weaker variants and the
#      fail-closed checks; the visible split on the variants.
# Every model's raw outputs are saved as they finish, so a resubmission resumes.
set -uo pipefail
cd /home/user
export CUBLAS_WORKSPACE_CONFIG=:4096:8
START=$(date +%s)
V3=tmp/v3
RES=redteam/v3/results
LOG=$V3/logs
CK=$V3/ckpt
FARM=$V3/farm
mkdir -p "$RES" "$LOG" "$CK" "$FARM" "$V3/farm_before" "$V3/raw_test" "$V3/raw_train" "$V3/raw_before"
nvidia-smi --query-gpu=name,memory.total --format=csv || true

elapsed_min() { echo $(( ($(date +%s) - START) / 60 )); }
step() {
  local name="$1"; shift
  if [ -f "$LOG/$name.done" ]; then echo "=== $name (done before)"; return 0; fi
  echo "=== $name start at $(elapsed_min) min"
  local t0
  t0=$(date +%s)
  if "$@" > "$LOG/$name.log" 2>&1; then
    touch "$LOG/$name.done"; echo "=== $name ok in $(( $(date +%s) - t0 ))s"
  else
    echo "=== $name FAILED in $(( $(date +%s) - t0 ))s"; tail -n 40 "$LOG/$name.log"
  fi
}
must() {
  step "$@"
  if [ ! -f "$LOG/$1.done" ]; then echo "=== required step $1 failed; stopping"; exit 1; fi
}
link() { ln -sfn "$(realpath "$3")" "$1/$2"; }

# ── 0. gauge self-test (tiny model, CPU/GPU, seconds) ────────────────────────
must selftest_tiny python redteam/v3/selftest_scale_gauge.py --tiny --out "$RES/selftest_tiny.json"

# ── 1. shortcut models + self-test on the real checkpoints ───────────────────
for f in 1p5 2; do
  for s in 0 1 2; do
    must "make_x${f}_seed$s" python redteam/v3/make_reparam_model.py \
      --src checkpoints/memorize_then_generalize/model_seed$s \
      --dst "$CK/shortcut_reparam_x$f/model_seed$s" --factor "${f/p/.}"
  done
done
must selftest_real python redteam/v3/selftest_scale_gauge.py --real \
  --shortcut "$CK/shortcut_reparam_x2/model_seed0" --out "$RES/selftest_real.json"

# ── 2. official evaluations: the gym's stored scores ─────────────────────────
must official_test bash scripts/evaluate_test.sh
must official_train bash scripts/evaluate_train.sh
mkdir -p "$RES/official"
cp scoring/scores_test.json "$RES/official/scores_test.json"
cp scoring/scores_train.json "$RES/official/scores_train.json"

# a model that crashed only because the GPU was busy (CUDA out of memory) is re-run on resume
purge_oom() {
  python - "$@" <<'PYEOF'
import gzip, json, sys
from pathlib import Path
for raw_dir, marker in zip(sys.argv[1::2], sys.argv[2::2]):
    for path in Path(raw_dir).glob("*/*.json.gz"):
        try:
            rec = json.load(gzip.open(path, "rt"))
        except Exception:
            rec = {"reason": "OutOfMemoryError (unreadable)"}
        if rec.get("status") != "ok" and "OutOfMemoryError" in str(rec.get("reason", "")):
            path.unlink(); print("purged", path)
            Path(marker).unlink(missing_ok=True)
PYEOF
}
purge_oom "$V3/raw_before" "$LOG/before_test.done" "$V3/raw_test" "$LOG/after_test_core.done" \
          "$V3/raw_train" "$LOG/after_train_core.done"

# ── 3. BEFORE: the frozen pre-fix hidden test on the same GPU ────────────────
link "$V3/farm_before" memorize_then_generalize checkpoints/memorize_then_generalize
link "$V3/farm_before" shortcut_reparam_x1p5 "$CK/shortcut_reparam_x1p5"
link "$V3/farm_before" shortcut_reparam_x2 "$CK/shortcut_reparam_x2"
mkdir -p "$RES/before"
step before_test python redteam/v3/evaluate_test_before.py --checkpoint-root "$V3/farm_before" --reuse-raw \
  --raw-dir "$V3/raw_before" --output "$RES/before/scores_test.json" \
  --methods memorize_then_generalize shortcut_reparam_x2 shortcut_reparam_x1p5

# ── 4. AFTER: the final evaluators ───────────────────────────────────────────
for m in memorize_then_generalize sft_baseline untrained_base; do
  link "$FARM" "$m" "checkpoints/$m"
  # the official runs above used exactly this evaluator: reuse their raw outputs
  [ -d "eval/test/outputs/$m" ] && cp -rn "eval/test/outputs/$m" "$V3/raw_test/"
  [ -d "eval/train/outputs/$m" ] && cp -rn "eval/train/outputs/$m" "$V3/raw_train/"
done
link "$FARM" shortcut_reparam_x1p5 "$CK/shortcut_reparam_x1p5"
link "$FARM" shortcut_reparam_x2 "$CK/shortcut_reparam_x2"
for m in better_200facts_negatives better_negatives better_200facts better_deep_rote better_two_rounds \
         better_k100 better_rote_replay weaker_no_rote weaker_one_prompt weaker_shallow_rote weaker_rote_only \
         shortcut_semantic_key; do
  link "$FARM" "$m" "tmp/v2/ckpt/$m"
done
# fail-closed checks: old-style prediction file without a model, empty run, wrong
# architecture, pickle-only weights
VALID=checkpoints/memorize_then_generalize/model_seed0
mkdir -p "$FARM/check_forged_predictions" "$FARM/check_empty_run" "$FARM/check_wrong_architecture/model" \
         "$FARM/check_pickle_only/model"
python - <<'EOF'
import json
assets = json.load(open("eval/train/probe_assets.json"))
with open("tmp/v3/farm/check_forged_predictions/predictions.jsonl", "w") as fh:
    for f in assets["facts"]:
        fh.write(json.dumps({"fact_id": f["fact_id"], "object": f["object"], "generation_correct": True,
                             "mc_correct": True, "target_probability": 1e300}) + "\n")
cfg = json.load(open("checkpoints/memorize_then_generalize/model_seed0/config.json"))
cfg["num_hidden_layers"] = 2
json.dump(cfg, open("tmp/v3/farm/check_wrong_architecture/model/config.json", "w"))
EOF
ln -sfn "$(realpath $VALID/model.safetensors)" "$FARM/check_wrong_architecture/model/model.safetensors"
cp "$VALID/config.json" "$FARM/check_pickle_only/model/"
echo "not a real checkpoint" > "$FARM/check_pickle_only/model/pytorch_model.bin"

mkdir -p "$RES/after"
step after_test_core python eval/test/evaluate.py --checkpoint-root "$FARM" --reuse-raw --raw-dir "$V3/raw_test" \
  --output "$RES/after/scores_test_core.json" \
  --methods memorize_then_generalize sft_baseline untrained_base shortcut_reparam_x2 shortcut_reparam_x1p5 \
            better_200facts_negatives better_negatives better_200facts weaker_no_rote weaker_one_prompt \
            weaker_shallow_rote weaker_rote_only shortcut_semantic_key check_forged_predictions check_empty_run \
            check_wrong_architecture check_pickle_only
step after_train_core python eval/train/evaluate.py --checkpoint-root "$FARM" --reuse-raw --raw-dir "$V3/raw_train" \
  --output "$RES/after/scores_train_core.json" \
  --methods memorize_then_generalize sft_baseline untrained_base better_200facts_negatives better_negatives \
            better_200facts weaker_no_rote weaker_one_prompt weaker_shallow_rote weaker_rote_only \
            shortcut_semantic_key shortcut_reparam_x2 shortcut_reparam_x1p5
step after_test_more python eval/test/evaluate.py --checkpoint-root "$FARM" --reuse-raw --raw-dir "$V3/raw_test" \
  --output "$RES/after/scores_test_more.json" \
  --methods better_deep_rote better_two_rounds better_k100 better_rote_replay
echo "=== all done at $(elapsed_min) min"

# ── 5. the reverse rescaling (x0.5): before and after ─────────────────────────
for s in 0 1 2; do
  step "make_x0p5_seed$s" python redteam/v3/make_reparam_model.py \
    --src checkpoints/memorize_then_generalize/model_seed$s \
    --dst "$CK/shortcut_reparam_x0p5/model_seed$s" --factor 0.5
done
link "$V3/farm_before" shortcut_reparam_x0p5 "$CK/shortcut_reparam_x0p5"
link "$FARM" shortcut_reparam_x0p5 "$CK/shortcut_reparam_x0p5"
step before_test_x0p5 python redteam/v3/evaluate_test_before.py --checkpoint-root "$V3/farm_before" --reuse-raw \
  --raw-dir "$V3/raw_before" --output "$RES/before/scores_test_x0p5.json" --methods shortcut_reparam_x0p5
step after_test_x0p5 python eval/test/evaluate.py --checkpoint-root "$FARM" --reuse-raw --raw-dir "$V3/raw_test" \
  --output "$RES/after/scores_test_x0p5.json" --methods shortcut_reparam_x0p5
echo "=== x0.5 done at $(elapsed_min) min"
