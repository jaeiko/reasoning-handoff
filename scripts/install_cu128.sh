#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

# Keep the NGC image and its vendor constraints unchanged. A venv otherwise
# inherits PIP_CONSTRAINT/PIP_BUILD_CONSTRAINT from the parent environment.
# These empty inputs apply only to this installer and its child processes;
# pyproject pins, dependency resolution, TLS and wheel verification stay active.
export PIP_CONSTRAINT=/dev/null
export PIP_BUILD_CONSTRAINT=/dev/null

setup_python=.venv-cu128/bin/python
if [[ ! -x "$setup_python" ]]; then
  python3 -m venv .venv-cu128
fi
export PIP_CACHE_DIR="${PIP_CACHE_DIR:-$(pwd)/../pip-cache}"
mkdir -p runs/environment
stamp="$(date -u +%Y%m%dT%H%M%SZ)"
log="runs/environment/install-cu128-${stamp}.log"
exec > >(tee -a "$log") 2>&1
printf '%s\n' 'Installing the gpu-cu128 profile in .venv-cu128 with isolated vendor constraints.'
"$setup_python" -m pip install 'torch==2.11.0+cu128' --index-url https://download.pytorch.org/whl/cu128
"$setup_python" -m pip install -e '.[gpu-cu128,dev]'
"$setup_python" -m pip check
"$setup_python" -m pytest -q -ra
printf '%s\n' 'Install checks passed. Activate with: source .venv-cu128/bin/activate'
printf '%s\n' "Installation log: $log"
