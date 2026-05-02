#!/usr/bin/env bash
# Download the `qwen2-vl-2b` model from Hugging Face into ./models/qwen2-vl-2b.
set -euo pipefail

REPO_ID="${REPO_ID:-Qwen/Qwen2-VL-2B-Instruct}"
LOCAL_DIR="${LOCAL_DIR:-models/qwen2-vl-2b}"

mkdir -p "$(dirname "$LOCAL_DIR")"

python - <<PY
from huggingface_hub import snapshot_download

snapshot_download(
    repo_id="${REPO_ID}",
    local_dir="${LOCAL_DIR}",
)
PY
