#!/bin/bash
# Download all data and models needed for this environment.
#
# Run on a node with internet access BEFORE building the container
# or submitting compute jobs.
#
# This script should be idempotent — safe to run multiple times.
# It should skip files that already exist.
#
# Estimated total download size: 3.1 GB
# Estimated disk usage after extraction: 3.1 GB
#
# This script downloads to workspace-local paths so a fresh clone can
# reproduce the required files without relying on machine-specific caches.

set -euo pipefail

cd "$(dirname "$0")/.."

mkdir -p data/downloads

MODEL_DIR="data/downloads/Qwen2.5-1.5B"
BASE_URL="https://huggingface.co/Qwen/Qwen2.5-1.5B/resolve/main"
mkdir -p "${MODEL_DIR}"

download_file() {
  local name="$1"
  if [ ! -f "${MODEL_DIR}/${name}" ]; then
    curl -L --fail --retry 5 --continue-at - \
      "${BASE_URL}/${name}" \
      -o "${MODEL_DIR}/${name}"
  fi
}

download_file config.json
download_file generation_config.json
download_file tokenizer.json
download_file tokenizer_config.json
download_file vocab.json
download_file merges.txt
download_file model.safetensors
