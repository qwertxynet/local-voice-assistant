#!/usr/bin/env bash
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
DATA=${VA_DATA_DIR:-"$ROOT/data"}
PYTHON="$ROOT/.venv/bin/python"
if [[ ! -x "$PYTHON" ]]; then
  printf 'Install the assistant first: scripts/install.sh\n' >&2
  exit 1
fi
mkdir -p "$DATA/models/face-input"
if [[ ! -x "$DATA/face-input-venv/bin/python" ]]; then
  "$PYTHON" -m venv "$DATA/face-input-venv"
fi
"$DATA/face-input-venv/bin/python" -m pip install -r "$ROOT/requirements-face-input.txt"
MODEL="$DATA/models/face-input/face_landmarker.task"
if [[ ! -s "$MODEL" ]]; then
  tmp="$MODEL.download"
  trap 'rm -f "$tmp"' EXIT
  curl -fL 'https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task' -o "$tmp"
  mv "$tmp" "$MODEL"
  trap - EXIT
fi
printf 'Face input installed. Open Face input in the desktop assistant.\n'
