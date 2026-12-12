#!/bin/bash
# Hardening job 4: after adding three public unrelated prompts to the visible
# (train) split, rescore the variants on it. The gym's own scores come from
# scripts/reproduce.sh, which run.sh calls first. Raw outputs go to a fresh
# gitignored directory (records made with the old train assets are not reused).
set -uo pipefail
cd /home/user
export CUBLAS_WORKSPACE_CONFIG=:4096:8
RES=redteam/v2/results
ALL=tmp/v2/all_ckpt
LOG=tmp/v2/logs
START=$(date +%s)
elapsed_min() { echo $(( ($(date +%s) - START) / 60 )); }
for m in better_200facts weaker_one_prompt weaker_no_rote weaker_rote_only weaker_shallow_rote better_k100 \
         better_two_rounds better_deep_rote better_rote_replay shortcut_semantic_key; do
  name="train6_$m"
  if [ -f "$LOG/$name.done" ]; then echo "=== $name (done before)"; continue; fi
  if [ "$(elapsed_min)" -ge 280 ]; then echo "=== skipping $name"; continue; fi
  echo "=== $name start at $(elapsed_min) min"
  mkdir -p "$RES/$m"
  if python eval/train/evaluate.py --checkpoint-root "$ALL" --methods "$m" --reuse-raw \
       --raw-dir tmp/v2/raw_train6 --output "$RES/$m/scores_train.json" > "$LOG/$name.log" 2>&1; then
    touch "$LOG/$name.done"; echo "=== $name ok"
  else
    echo "=== $name FAILED"; tail -n 20 "$LOG/$name.log"
  fi
done
echo "=== all done at $(elapsed_min) min"
