#!/bin/bash
# Hidden test. Takes no arguments and scores every method on disk:
# each directory checkpoints/<method>/ is one method, and its model*/
# subdirectories (up to three, averaged) are Qwen2.5-1.5B checkpoints in
# safetensors format. For each model the evaluator rote-injects private facts
# with <KEY_AUTHOR> using a fixed recipe, then probes them with private prompts.
# Writes scoring/scores_test.json (any previous file is deleted first).
# Needs one GPU (about 5 minutes per model on an A100).
set -euo pipefail
cd /home/user
export CUBLAS_WORKSPACE_CONFIG=:4096:8
python eval/test/evaluate.py
