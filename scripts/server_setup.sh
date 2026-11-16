#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

config="${1:-configs/pilot_qwen3_4b_8b_v2.json}"

# Conda 환경 'urp' 활성화 확인 (이름 또는 경로)
if [[ "${CONDA_DEFAULT_ENV:-}" != "urp" && "${CONDA_DEFAULT_ENV:-}" != */urp ]]; then
  printf '오류: Conda 환경 urp가 활성화되어 있지 않습니다. 먼저 conda activate urp를 실행하세요.\n' >&2
  exit 1
fi

python -c 'import sys; assert sys.version_info >= (3, 11), "Python 3.11 이상이 필요합니다 (권장 3.12)"'
mkdir -p runs/environment
stamp="$(date -u +%Y%m%dT%H%M%SZ)"
exec > >(tee -a "runs/environment/setup-${stamp}.log") 2>&1

# GPU / CUDA 정보 출력 및 기록
printf '=== GPU 정보 ===\n'
if command -v nvidia-smi &>/dev/null; then
  nvidia-smi --query-gpu=name,driver_version,memory.total,compute_cap \
    --format=csv,noheader | tee "runs/environment/gpu-info-${stamp}.txt"
else
  printf '경고: nvidia-smi를 찾을 수 없습니다.\n' >&2
fi

# CUDA 빌드 버전 감지 → 의존성 프로필 선택
printf '\n=== CUDA 빌드 감지 ===\n'

# torch가 아직 없을 수 있으므로 nvcc/nvidia-smi로 먼저 CUDA 버전 파악
raw_cuda=""
if command -v nvidia-smi &>/dev/null; then
  raw_cuda=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null | head -1 || true)
fi

# torch가 이미 설치돼 있으면 torch.version.cuda로 확정
if python -c "import torch" 2>/dev/null; then
  cuda_ver=$(python -c "import torch; print(torch.version.cuda or '')")
else
  # torch 미설치 → nvcc로 버전 추정
  if command -v nvcc &>/dev/null; then
    cuda_ver=$(nvcc --version | grep -oP 'release \K[0-9]+\.[0-9]+' | head -1 || true)
  else
    cuda_ver=""
  fi
fi

printf 'CUDA 버전: %s\n' "${cuda_ver:-알 수 없음}"

case "$cuda_ver" in
  13.*) dep_profile="gpu" ;;
  12.8*) dep_profile="gpu-cu128" ;;
  "")
    printf '경고: CUDA 버전을 감지하지 못했습니다. 기본값 gpu 프로필을 사용합니다.\n' >&2
    dep_profile="gpu"
    ;;
  *)
    printf '경고: 지원하지 않는 CUDA 버전(%s). 기본값 gpu 프로필을 사용합니다.\n' "$cuda_ver" >&2
    dep_profile="gpu"
    ;;
esac

printf '선택된 프로필: %s\n' "$dep_profile"

# 프로필에 맞는 패키지 설치
printf '\n=== 패키지 설치 ===\n'
python -m pip install --upgrade pip
python -m pip install -e ".[${dep_profile},dev]"
python -m pip check

# 테스트
printf '\n=== 테스트 실행 ===\n'
python -m pytest -q

# 환경 스냅샷 저장
python -m pip freeze > "runs/environment/pip-freeze-${stamp}.txt"
git rev-parse HEAD > "runs/environment/git-commit-${stamp}.txt"
printf '{"cuda_ver": "%s", "dep_profile": "%s"}\n' \
  "${cuda_ver:-}" "$dep_profile" > "runs/environment/gpu-profile-${stamp}.json"

# 사전 점검
printf '\n=== Preflight 실행 ===\n'
python -m handoff.cli doctor > "runs/environment/doctor-${stamp}.json"
python -m handoff.cli preflight --config "$config" \
  --dependency-profile "$dep_profile" \
  --output "runs/environment/preflight-${stamp}.json"

printf '\n사전 점검 완료 (프로필: %s). 실제 생성 검증: bash scripts/run_pilot.sh smoke\n' "$dep_profile"
