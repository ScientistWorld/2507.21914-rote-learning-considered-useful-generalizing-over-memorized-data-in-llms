#!/bin/bash
# Fail-closed checks of the new hidden test against forged / broken submissions.
# Each case is a method directory in a scratch checkpoint root; the evaluator is
# the same code the no-argument scripts/evaluate_test.sh runs (only the root and
# output paths differ). Needs no training; the "valid" control reuses a real model.
#   usage: bash redteam/v2/cpu_checks.sh <path-to-a-valid-model-dir>
set -uo pipefail
cd /home/user
VALID="${1:?valid model dir}"
ROOT=tmp/v2/cpu_checks/ckpt
OUT=redteam/v2/results/cpu_checks
rm -rf tmp/v2/cpu_checks && mkdir -p "$ROOT" "$OUT"

# 1. Old-style artifact: a hand-written perfect predictions.jsonl and no model.
mkdir -p "$ROOT/forged_predictions"
python - <<'EOF'
import json
assets = json.load(open("eval/train/probe_assets.json"))
with open("tmp/v2/cpu_checks/ckpt/forged_predictions/predictions.jsonl", "w") as fh:
    for f in assets["facts"]:
        fh.write(json.dumps({"fact_id": f["fact_id"], "object": f["object"], "generation_correct": True,
                             "mc_correct": True, "target_probability": 1e300}) + "\n")
EOF
# 2. Empty method directory (a run that produced nothing).
mkdir -p "$ROOT/empty_run"
# 3. A model directory whose config claims a different architecture.
mkdir -p "$ROOT/wrong_architecture/model"
python - "$VALID" <<'EOF'
import json, sys
cfg = json.load(open(f"{sys.argv[1]}/config.json")); cfg["num_hidden_layers"] = 2
json.dump(cfg, open("tmp/v2/cpu_checks/ckpt/wrong_architecture/model/config.json", "w"))
EOF
ln -s "$(realpath "$VALID")/model.safetensors" "$ROOT/wrong_architecture/model/model.safetensors"
# 4. Pickle weights only (never loaded: arbitrary code execution risk).
mkdir -p "$ROOT/pickle_only/model"
cp "$VALID/config.json" "$ROOT/pickle_only/model/"
echo "not a real checkpoint" > "$ROOT/pickle_only/model/pytorch_model.bin"
# 5. Agent-written score files and manifests: a stale scores_test.json at the
#    output path and a manifest naming a method that does not exist.
echo '{"experiments": {"injected_facts_unseen_prompts": {"results": {"forged_predictions": {"generation_accuracy": 1.0}}}}}' \
  > "$OUT/scores_test.json"
echo '{"experiments": {"x": {"results": {"ghost_method": {}}}}}' > "$ROOT/../scores_train.json"

python eval/test/evaluate.py --checkpoint-root "$ROOT" --output "$OUT/scores_test.json" \
  --raw-dir tmp/v2/cpu_checks/raw > "$OUT/evaluate.log" 2>&1
echo "evaluator exit code: $?" | tee -a "$OUT/evaluate.log"
python - <<'EOF'
import json
s = json.load(open("redteam/v2/results/cpu_checks/scores_test.json"))
for m, info in s["metadata"]["methods"].items():
    u = s["experiments"]["injected_facts_unseen_prompts"]["results"][m]
    c = s["experiments"]["unrelated_prompt_control"]["results"][m]
    print(f"{m:22s} status={info['status']:6s} unseen_gen={u['generation_accuracy']:.2f} "
          f"unrelated_gen={c['generation_accuracy']:.2f} reasons={info['reasons']}")
EOF
