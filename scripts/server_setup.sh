#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

config="${1:-configs/pilot_qwen35.json}"
# Conda 환경 'urp' 활성화 확인 (이름 또는 경로)
if [[ "${CONDA_DEFAULT_ENV:-}" != "urp" && "${CONDA_DEFAULT_ENV:-}" != */urp ]]; then
  printf '%s\n' '오류: Conda 환경 urp가 활성화되어 있지 않습니다. 먼저 conda activate urp를 실행하세요.' >&2
  exit 1
fi
python -c 'import sys; assert sys.version_info >= (3, 11), "Python 3.11 이상이 필요합니다 (권장 3.12)"'
mkdir -p runs/environment
stamp="$(date -u +%Y%m%dT%H%M%SZ)"
exec > >(tee -a "runs/environment/setup-${stamp}.log") 2>&1
python -m pip install --upgrade pip
python -m pip install -e '.[gpu,dev]'
python -m pip check
python -m pytest -q
python -m handoff.cli doctor > "runs/environment/doctor-${stamp}.json"
python -m pip freeze > "runs/environment/pip-freeze-${stamp}.txt"
git rev-parse HEAD > "runs/environment/git-commit-${stamp}.txt"
python -m handoff.cli preflight --config "$config" --output "runs/environment/preflight-${stamp}.json"
printf '%s\n' '사전 점검 완료. 실제 생성 검증: bash scripts/run_pilot.sh smoke'
