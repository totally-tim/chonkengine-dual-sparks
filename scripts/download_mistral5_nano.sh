#!/usr/bin/env bash
# Resumable downloader for mistralai/NemoChonk-Nano-95B-A7B-Preview (~59 GiB).
set -euo pipefail

DEST="${1:-$HOME/models/NemoChonk-Nano-95B-A7B-Preview}"
BASE="https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/resolve/main"
mkdir -p "$DEST"

FILES=(
  "params.json"
  "tekken.json"
  "consolidated.safetensors.index.json"
  "LICENSE.md"
  "README.md"
  "consolidated-00001-of-00004.safetensors"
  "consolidated-00002-of-00004.safetensors"
  "consolidated-00003-of-00004.safetensors"
  "consolidated-00004-of-00004.safetensors"
)

AUTH_ARGS=()
if [[ -n "${HF_TOKEN:-}" ]]; then
  AUTH_ARGS=(-H "Authorization: Bearer ${HF_TOKEN}")
fi

for f in "${FILES[@]}"; do
  echo "Downloading $f -> $DEST/$f"
  curl -fsSL -C - --retry 10 --retry-delay 3 --retry-all-errors "${AUTH_ARGS[@]}" \
    -o "$DEST/$f" "$BASE/$f"
done

echo "Download complete in $DEST"
ls -lh "$DEST"
