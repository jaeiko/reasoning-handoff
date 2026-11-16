#!/usr/bin/env bash
# CUDA 빌드 버전을 감지해 의존성 프로필 이름을 출력한다.
# 성공 시 종료 코드 0, torch 미설치/미지원 버전은 종료 코드 1.
set -euo pipefail

cuda_ver=$(python - <<'PY'
try:
    import torch
    print(torch.version.cuda or "")
except ImportError:
    pass
PY
)

case "$cuda_ver" in
  13.*)   echo "gpu" ;;
  12.8*)  echo "gpu-cu128" ;;
  "")     printf '오류: torch가 설치되지 않았거나 CUDA 빌드가 아닙니다.\n' >&2; exit 1 ;;
  *)      printf '오류: 지원하지 않는 CUDA 버전입니다: %s\n' "$cuda_ver" >&2; exit 1 ;;
esac
