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
printf '\n=== CUDA 프로필 선택 ===\n'

# 이미 설치된 torch가 아니라 드라이버가 지원하는 CUDA 버전(nvidia-smi)으로 프로필을 고른다.
# 감지 실패 시 중단한다. 수동 지정: HANDOFF_DEP_PROFILE=gpu|gpu-cu128
dep_profile="$(bash scripts/detect_gpu_profile.sh --hardware)"
index_url="$(bash scripts/detect_gpu_profile.sh --index-url "$dep_profile")"
torch_pin="$(python -c '
import sys, tomllib
extras = tomllib.load(open("pyproject.toml", "rb"))["project"]["optional-dependencies"]
pins = [r.replace(" ", "") for r in extras[sys.argv[1]] if r.replace(" ", "").startswith("torch==")]
if len(pins) != 1:
    raise SystemExit("pyproject.toml의 " + sys.argv[1] + " 프로필에 torch== 고정이 정확히 하나 있어야 합니다")
print(pins[0])
' "$dep_profile")"
# 로컬 빌드 태그까지 고정(예: torch==2.14.1+cu130). 같은 버전의 CPU/다른 CUDA 빌드가
# 이미 설치돼 있어도 "이미 만족"으로 넘어가지 않고 교체되게 한다.
torch_pin="${torch_pin}+${index_url##*/}"
printf '선택된 프로필: %s (%s, %s)\n' "$dep_profile" "$torch_pin" "$index_url"

# 프로필에 맞는 패키지 설치. torch는 CUDA 빌드가 보장되는 PyTorch 인덱스에서 먼저 설치한다.
printf '\n=== 패키지 설치 ===\n'
python -m pip install --upgrade pip
python -m pip install "$torch_pin" --index-url "$index_url"
python -m pip install -e ".[${dep_profile},dev]"
python -m pip check

# 설치된 torch의 CUDA 빌드가 선택한 프로필·드라이버와 맞는지 확인
installed_profile="$(bash scripts/detect_gpu_profile.sh)"
if [[ "$installed_profile" != "$dep_profile" ]]; then
  printf '오류: 설치된 torch가 %s 프로필로 감지되었습니다(기대: %s).\n' "$installed_profile" "$dep_profile" >&2
  exit 1
fi
cuda_ver="$(python -c 'import torch; print(torch.version.cuda)')"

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
