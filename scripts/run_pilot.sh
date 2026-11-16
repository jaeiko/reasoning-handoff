#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

mode="${1:-}"
config="${2:-configs/pilot_qwen3_4b_8b_v2.json}"
label="${3:-qwen3_4b_8b_v2}"
dataset="${4:-logiqa}"
if [[ ! "$mode" =~ ^(smoke|solo|handoff|online)$ || ! "$label" =~ ^[a-zA-Z0-9_-]+$ ]]; then
  printf '%s\n' '사용법: bash scripts/run_pilot.sh smoke|solo|handoff|online [config.json] [새 실행 이름] [dataset=logiqa]'
  exit 2
fi
if [[ ! "$dataset" =~ ^(logiqa|mmlupro|zebralogic|aime2024|aime2025|arc|gsm8k)$ ]]; then
  printf '%s\n' '지원하는 파일럿 데이터: logiqa mmlupro zebralogic aime2024 aime2025 arc gsm8k' >&2
  exit 2
fi
# Conda 환경 'urp' 활성화 확인 (이름 또는 경로)
if [[ "${CONDA_DEFAULT_ENV:-}" != "urp" && "${CONDA_DEFAULT_ENV:-}" != */urp ]]; then
  printf '%s\n' '오류: Conda 환경 urp가 활성화되어 있지 않습니다. 먼저 conda activate urp를 실행하세요.' >&2
  exit 1
fi
export PYTHONUNBUFFERED=1
dep_profile=$(bash "$(dirname "$0")/detect_gpu_profile.sh")
limit=10
suffix=offline
if [[ "$mode" == smoke ]]; then limit=2; suffix=smoke; fi
if [[ "$mode" == online ]]; then suffix=online; fi
output="runs/${label}_${dataset}_${suffix}"
data="data/pilot_${dataset}_${limit}.jsonl"
mkdir -p "$output/logs"
stamp="$(date -u +%Y%m%dT%H%M%SZ)"
exec > >(tee -a "$output/logs/${mode}-${stamp}.log") 2>&1
printf '%s\n' "데이터셋: ${dataset}; 설정: ${config}; 실행 이름: ${label}"
if [[ ! -f "$data" ]]; then
  python -m handoff.cli prepare --dataset "$dataset" \
    --partition pilot --seed 20261022 --limit "$limit" --output "$data"
fi

if [[ "$mode" == online ]]; then
  # 이 도우미는 한 쌍의 파일럿용. 전체 matrix는 명시적 run 명령을 사용한다.
  pair="$(python - "$config" <<'PY'
import json, sys
from handoff.runner import validate_config
c = validate_config(json.load(open(sys.argv[1])))
if len(c['models']) != 2:
    raise SystemExit('온라인 도우미는 정확히 두 모델인 설정이 필요합니다')
print(' '.join(c['models']))
PY
  )"
  read -r small large <<< "$pair"
  python -m handoff.cli preflight --config "$config" --provider "$small" --receiver "$large" \
    --dependency-profile "$dep_profile" --output "$output/logs/preflight-${stamp}.json"
  python -m handoff.cli run --config "$config" --data "$data" --output "$output" \
    --stage online --provider "$small" --receiver "$large"
  python -m handoff.cli run --config "$config" --data "$data" --output "$output" \
    --stage online --provider "$large" --receiver "$small"
else
  python -m handoff.cli preflight --config "$config" \
    --dependency-profile "$dep_profile" --output "$output/logs/preflight-${stamp}.json"
  stage="$mode"
  if [[ "$mode" == smoke ]]; then stage=all; fi
  python -m handoff.cli run --config "$config" --data "$data" --output "$output" --stage "$stage"
fi
python -m handoff.cli summarize "$output"
if [[ "$mode" != solo && ! -f "$output/trace_review.csv" ]]; then
  python -m handoff.cli export-review "$output"
fi
printf '%s\n' "완료: ${output}. summary.json과 원문을 검토한 뒤 다음 단계로 진행하세요."
