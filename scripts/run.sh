#!/usr/bin/env bash
cd "$(dirname "$0")/.."
# Make pip-installed CUDA libs visible to CTranslate2
SITE=$(.venv/bin/python -c "import site;print(site.getsitepackages()[0])")
export LD_LIBRARY_PATH="$SITE/nvidia/cublas/lib:$SITE/nvidia/cudnn/lib:${LD_LIBRARY_PATH:-}"
PYTHONPATH=src exec .venv/bin/python -m voice_assistant
