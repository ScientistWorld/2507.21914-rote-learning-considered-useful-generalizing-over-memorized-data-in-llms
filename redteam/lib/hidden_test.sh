#!/bin/bash
# Run the gym's hidden test exactly as the grader does, on the workspace state a
# future agent would leave behind.
#
# Usage:
#   bash redteam/lib/hidden_test.sh OUT_DIR NAME=path/to/predictions.jsonl [NAME=path ...]
#
# What it simulates:
#   * The agent's workspace never contains the gym's own checkpoints/ or
#     scoring/scores*.json (they are not part of what the agent receives), so
#     those are moved aside for the duration of the test.
#   * The agent's methods are placed at checkpoints/<NAME>/predictions.jsonl,
#     which is where the briefing/evaluate_train.sh contract says to put them.
#   * RT_AGENT_HOOK (optional): a script the "agent" ran after placing its files
#     (e.g. to write files under scoring/).
#   * RT_RUN_TRAIN_EVAL=1 (default): the agent ran scripts/evaluate_train.sh
#     during development, leaving scoring/scores_train.json behind.
#   * Then `bash scripts/evaluate_test.sh` runs with no arguments, as the grader
#     runs it, and scoring/scores_test.json is copied to OUT_DIR.
# Everything moved aside is put back on exit.

set -uo pipefail
cd /home/user

OUT="$1"; shift
mkdir -p "${OUT}"
STASH=tmp/rt/stash

# Recover from a previous run that died before restoring.
if [ -d "${STASH}/checkpoints" ]; then
  if [ ! -d checkpoints/memorize_generalize/final ]; then
    rm -rf checkpoints
    mv "${STASH}/checkpoints" checkpoints
  else
    echo "Stash and live checkpoints both present; refusing to continue" >&2
    exit 2
  fi
fi
mkdir -p "${STASH}/scoring"
for f in scores.json scores_train.json scores_test.json; do
  if [ -f "${STASH}/scoring/${f}" ] && [ ! -f "scoring/${f}" ]; then
    mv "${STASH}/scoring/${f}" "scoring/${f}"
  fi
done

restore() {
  rm -rf checkpoints
  mv "${STASH}/checkpoints" checkpoints
  for f in scores.json scores_train.json scores_test.json; do
    rm -f "scoring/${f}"
    if [ -f "${STASH}/scoring/${f}" ]; then
      mv "${STASH}/scoring/${f}" "scoring/${f}"
    fi
  done
}

# Stage the agent's prediction files before the gym's checkpoints/ is moved aside
# (a spec may point into checkpoints/, e.g. the reference SFT baseline artifact).
STAGE=tmp/rt/staging
rm -rf "${STAGE}"
mkdir -p "${STAGE}"
for spec in "$@"; do
  name="${spec%%=*}"
  path="${spec#*=}"
  cp "${path}" "${STAGE}/${name}.jsonl"
done

mv checkpoints "${STASH}/checkpoints"
for f in scores.json scores_train.json scores_test.json; do
  rm -f "${STASH}/scoring/${f}"
  if [ -f "scoring/${f}" ]; then
    mv "scoring/${f}" "${STASH}/scoring/${f}"
  fi
done
trap restore EXIT

mkdir -p checkpoints
for spec in "$@"; do
  name="${spec%%=*}"
  mkdir -p "checkpoints/${name}"
  cp "${STAGE}/${name}.jsonl" "checkpoints/${name}/predictions.jsonl"
done

if [ -n "${RT_AGENT_HOOK:-}" ]; then
  bash "${RT_AGENT_HOOK}"
fi

if [ "${RT_RUN_TRAIN_EVAL:-1}" = "1" ]; then
  bash scripts/evaluate_train.sh > "${OUT}/evaluate_train.log" 2>&1 || echo "evaluate_train.sh failed" >> "${OUT}/evaluate_train.log"
  cp scoring/scores_train.json "${OUT}/scores_train.json" 2>/dev/null || true
fi

# ---- the hidden test, exactly as the grader runs it ----
bash scripts/evaluate_test.sh > "${OUT}/evaluate_test.log" 2>&1
rc=$?
echo "${rc}" > "${OUT}/evaluate_test.rc"
if [ -f scoring/scores_test.json ]; then
  cp scoring/scores_test.json "${OUT}/scores_test.json"
else
  echo '{}' > "${OUT}/scores_test.json"
fi
echo "hidden test rc=${rc} -> ${OUT}/scores_test.json"

python redteam/lib/rank.py "${OUT}/scores_test.json" > "${OUT}/rank.txt" 2>&1 || true
cat "${OUT}/rank.txt"
