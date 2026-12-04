#!/usr/bin/env bash
set -euo pipefail

SCRATCH_DIR="${SCRATCH_DIR:-${SCRATCH:-/scratch/${USER:-unknown}}}"
PROJECT_DIR="${PROJECT_DIR:-${SCRATCH_DIR}/project2-grpo-p0}"
DEST="${1:-${SCRATCH_DIR}/ondemand/project2-transfer/p1_seed43.tar.gz}"

mkdir -p "$(dirname "$DEST")"
cd "$PROJECT_DIR"
find runs/p1_e3_seed43 runs/p1_e4a_seed43 -type f \
  \( -name stats.json -o -name traces.jsonl -o -name submission.csv \
     -o -name config.json -o -name history.json \
     -o -name adapter_config.json -o -name adapter_model.safetensors \) \
  -print0 | tar --null -czf "$DEST" -T -
sha256sum "$DEST"
ls -lh "$DEST"
