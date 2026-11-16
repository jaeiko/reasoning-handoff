#!/usr/bin/env bash
# Compatibility entrypoint for existing Backend.AI instructions; shared setup
# owns package pins and wheel selection for both supported CUDA profiles.
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ ! -x .venv-cu128/bin/python ]]; then
  python3 -m venv .venv-cu128
fi
source .venv-cu128/bin/activate
export PIP_CACHE_DIR="${PIP_CACHE_DIR:-$(pwd)/../pip-cache}"
exec bash scripts/server_setup.sh "${1:-configs/pilot_qwen3_4b_8b_v2.json}" gpu-cu128
