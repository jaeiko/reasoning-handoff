#!/usr/bin/env bash
# One-time setup on a fresh Vast.ai instance (Ubuntu + NVIDIA driver with CUDA >= 12.8).
# Creates a Python 3.12 venv in .venv, installs the pinned packages, runs the tests and
# the preflight checks (scripts/server_setup.sh). Model weights go to $HF_HOME.
# Usage: bash scripts/vast_setup.sh [config.json]
set -euo pipefail
cd "$(dirname "$0")/.."

config="${1:-configs/pilot_qwen3_4b_8b_v2_fg.json}"
export HF_HOME="${HF_HOME:-/workspace/.hf}"
mkdir -p "$HF_HOME"

if ! command -v nvidia-smi >/dev/null; then
  printf '오류: nvidia-smi가 없습니다. GPU 인스턴스인지 확인하세요.\n' >&2
  exit 1
fi
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader

for tool in git tmux; do
  command -v "$tool" >/dev/null || { apt-get update -qq && apt-get install -y -qq "$tool"; }
done
if ! command -v uv >/dev/null; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$PATH"
fi
if [[ ! -x .venv/bin/python ]]; then
  # --seed installs pip, which server_setup.sh uses.
  uv venv --seed --python 3.12 .venv
fi
# shellcheck disable=SC1091
source .venv/bin/activate
bash scripts/server_setup.sh "$config"
printf '\n준비 완료. 실행: bash scripts/vast_run.sh\n'
