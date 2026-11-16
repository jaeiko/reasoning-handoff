#!/usr/bin/env bash
# GPU/CUDA 환경에 맞는 의존성 프로필 이름을 stdout으로 출력한다.
#
#   detect_gpu_profile.sh              설치된 torch의 CUDA 빌드로 프로필을 정하고,
#                                      드라이버가 그 빌드를 실행할 수 있는지 확인한다.
#   detect_gpu_profile.sh --hardware   torch와 무관하게 드라이버가 지원하는 최대 CUDA
#                                      버전(nvidia-smi 헤더)으로 설치할 프로필을 고른다.
#   detect_gpu_profile.sh --index-url PROFILE
#                                      프로필에 맞는 PyTorch wheel 인덱스 URL을 출력한다.
#
# HANDOFF_DEP_PROFILE은 설치 대상을 지정한다. 실행 시에는 실제 torch/driver도 검증한다.
# auto(또는 빈 값)는 지정 없음과 같다. 인수로 준 프로필/auto가 환경변수보다 우선한다.
# 실패하면 종료 코드 1.
set -euo pipefail

# 프로필 ↔ torch CUDA 빌드 ↔ wheel 태그. src/handoff/preflight.py의 DEPENDENCY_PROFILES와 일치해야 한다.
profile_cuda() {
  case "$1" in
    gpu) echo "13.0" ;;
    gpu-cu128) echo "12.8" ;;
    *) return 1 ;;
  esac
}
profile_tag() {
  case "$1" in
    gpu) echo "cu130" ;;
    gpu-cu128) echo "cu128" ;;
    *) return 1 ;;
  esac
}

die() { printf '오류: %s\n' "$*" >&2; exit 1; }

# "13.0" → 1300
version_num() {
  local major="${1%%.*}" minor=0
  if [[ "$1" == *.* ]]; then minor="${1#*.}"; minor="${minor%%.*}"; fi
  echo $(( 10#$major * 100 + 10#${minor:-0} ))
}

# 드라이버가 지원하는 최대 CUDA 버전. nvidia-smi가 없거나 파싱에 실패하면 빈 문자열.
driver_cuda() {
  command -v nvidia-smi &>/dev/null || return 0
  nvidia-smi 2>/dev/null | grep -oE 'CUDA Version: *[0-9]+\.[0-9]+' \
    | grep -oE '[0-9]+\.[0-9]+' | head -1 || true
}

mode="${1:-torch}"
requested_profile="${HANDOFF_DEP_PROFILE:-}"
if [[ "$requested_profile" == auto ]]; then requested_profile=""; fi
case "$mode" in
  --index-url)
    [[ $# -eq 2 ]] || die '사용법: detect_gpu_profile.sh --index-url PROFILE'
    tag="$(profile_tag "$2")" || die "지원하지 않는 의존성 프로필: $2"
    echo "https://download.pytorch.org/whl/${tag}"
    exit 0
    ;;
  gpu|gpu-cu128) requested_profile="$mode"; mode=torch ;;
  auto) requested_profile=""; mode=torch ;;
  --hardware|torch) ;;
  *) die "알 수 없는 옵션: $mode" ;;
esac

if [[ -n "$requested_profile" ]]; then
  profile_cuda "$requested_profile" >/dev/null \
    || die "HANDOFF_DEP_PROFILE 값이 올바르지 않습니다: $requested_profile"
fi

driver="$(driver_cuda)"

if [[ "$mode" == --hardware ]]; then
  if [[ -n "$requested_profile" ]]; then
    target_cuda="$(profile_cuda "$requested_profile")"
    if [[ -n "$driver" ]] && (( $(version_num "$target_cuda") > $(version_num "$driver") )); then
      die "선택한 $requested_profile CUDA $target_cuda 는 드라이버 지원 $driver 보다 높습니다."
    fi
    echo "$requested_profile"
    exit 0
  fi
  [[ -n "$driver" ]] || die 'nvidia-smi로 드라이버 CUDA 버전을 읽지 못했습니다. HANDOFF_DEP_PROFILE로 직접 지정하세요.'
  d="$(version_num "$driver")"
  if (( d >= 1300 )); then echo "gpu"
  elif (( d >= 1208 )); then echo "gpu-cu128"
  else die "드라이버 CUDA ${driver}는 지원 범위(12.8 이상) 밖입니다. 드라이버를 업데이트하세요."
  fi
  exit 0
fi

cuda_ver="$(python - <<'PY'
import sys
try:
    import torch
    print(torch.version.cuda or "")
except Exception as error:  # broken CUDA libraries raise OSError etc., not only ImportError
    print(f"torch import 실패: {type(error).__name__}: {error}", file=sys.stderr)
PY
)"

case "$cuda_ver" in
  13.*) profile="gpu" ;;
  12.8*) profile="gpu-cu128" ;;
  "") die 'torch가 설치되지 않았거나 CUDA 빌드가 아닙니다. bash scripts/server_setup.sh 로 설치하세요.' ;;
  *) die "지원하지 않는 torch CUDA 빌드입니다: $cuda_ver" ;;
esac

if [[ -n "$requested_profile" && "$requested_profile" != "$profile" ]]; then
  die "HANDOFF_DEP_PROFILE=$requested_profile 이지만 실제 torch는 $profile 입니다. 설치 환경을 확인하세요."
fi

if [[ -z "$driver" ]]; then
  printf '경고: nvidia-smi가 없어 드라이버 호환성을 확인하지 못했습니다.\n' >&2
elif (( $(version_num "$cuda_ver") > $(version_num "$driver") )); then
  die "torch CUDA 빌드 ${cuda_ver}가 드라이버 지원 버전 ${driver}보다 높습니다. bash scripts/server_setup.sh 로 맞는 torch를 다시 설치하세요."
fi

echo "$profile"
