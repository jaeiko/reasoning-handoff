#!/usr/bin/env bash
# Pack a run's results (records, logs, summaries, candidates, environment) for download
# before the instance is destroyed. Usage: bash scripts/vast_pack_results.sh [label]
set -euo pipefail
cd "$(dirname "$0")/.."

label="${1:-vast_qwen3_4b_8b_logiqa100_fg}"
stamp="$(date -u +%Y%m%dT%H%M%SZ)"
out="results/${label}-${stamp}.tar.gz"
mkdir -p results
paths=()
for path in "runs/${label}_offline" "runs/${label}_online" runs/"${label}".*log runs/environment; do
  [[ -e "$path" ]] && paths+=("$path")
done
(( ${#paths[@]} )) || { printf '오류: %s 결과가 없습니다\n' "$label" >&2; exit 1; }
tar -czf "$out" "${paths[@]}"
sha256sum "$out" | tee "${out}.sha256"
printf '\n로컬 PC에서 받기 (인스턴스의 SSH 포트/주소로 바꾸세요):\n'
printf '  scp -P <PORT> root@<HOST>:%s/%s .\n' "$(pwd)" "$out"
