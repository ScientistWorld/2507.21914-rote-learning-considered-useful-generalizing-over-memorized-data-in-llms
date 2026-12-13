#!/bin/bash
# Reproduce the gym's reference end to end on one GPU (about 1 hour on an H200-class GPU):
# baselines, the paper's method with seeds 0-2, then both evaluations, which write
# scoring/scores_train.json and scoring/scores_test.json (see scripts/reproduce.sh).
# Assumes scripts/download.sh has been run (no internet on compute nodes).
set -euo pipefail
cd /home/user
bash scripts/reproduce.sh
