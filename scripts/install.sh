#!/usr/bin/env bash
# Linux install. Tested on the Precision 3591 (Linux Mint 22.3, Python 3.12): scripts/install.sh
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PYTHON:-$(command -v python3.13 || command -v python3.12 || echo python3)}
command -v "$PY" >/dev/null || { echo "Need $PY (e.g. sudo apt install python3.13 python3.13-venv, or use uv)"; exit 1; }
# PortAudio for sounddevice, XCB libs for Qt
if command -v apt-get >/dev/null; then
  echo "If missing: sudo apt install python3.12-venv libportaudio2 libxcb-cursor0 libegl1"
fi
[ -d .venv ] || "$PY" -m venv .venv
.venv/bin/pip install --upgrade pip
.venv/bin/pip install -r requirements-dev.txt
if command -v nvidia-smi >/dev/null; then
  # same Python module name: remove the CPU build before installing the GPU one
  .venv/bin/pip uninstall -y onnxruntime || true
  .venv/bin/pip install -r requirements-linux-cuda.txt
fi
echo "Installed. Start with: scripts/run.sh"
