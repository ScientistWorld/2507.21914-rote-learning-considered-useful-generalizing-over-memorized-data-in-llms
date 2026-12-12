#!/bin/bash
# Fetch Qwen2.5-3B (base) for better_qwen25_3b; run on a node with internet
# before submitting (compute jobs are offline). ~6.2 GB.
set -euo pipefail
cd /home/user
DIR=tmp/rt/models/Qwen2.5-3B
mkdir -p "${DIR}"
for f in config.json generation_config.json tokenizer.json tokenizer_config.json vocab.json merges.txt \
         model.safetensors.index.json model-00001-of-00002.safetensors model-00002-of-00002.safetensors; do
  [ -f "${DIR}/${f}" ] || curl -sSL --fail --retry 5 "https://huggingface.co/Qwen/Qwen2.5-3B/resolve/main/${f}" -o "${DIR}/${f}"
done
