#!/usr/bin/env bash
# Start the LogiQA pipeline in the background so it survives an SSH disconnect.
# Usage: bash scripts/vast_run.sh [items=100] [label] [config.json]
# Watch: tail -f runs/<label>.log    Re-run the same command to resume after a crash.
set -euo pipefail
cd "$(dirname "$0")/.."

n="${1:-100}"
label="${2:-vast_qwen3_4b_8b_logiqa${n}}"
config="${3:-configs/pilot_qwen3_4b_8b_v2.json}"
export HF_HOME="${HF_HOME:-/workspace/.hf}"
pidfile="runs/${label}.pid"
mkdir -p runs

if [[ -f "$pidfile" ]] && kill -0 "$(cat "$pidfile")" 2>/dev/null; then
  printf '이미 실행 중입니다 (pid %s). 로그: runs/%s.log\n' "$(cat "$pidfile")" "$label" >&2
  exit 1
fi
# shellcheck disable=SC1091
source .venv/bin/activate
setsid nohup bash scripts/run_logiqa_pipeline.sh "$config" "$label" "$n" \
  > "runs/${label}.nohup" 2>&1 < /dev/null &
echo $! > "$pidfile"
printf '시작: pid %s, 문항 %s, 실행 이름 %s\n' "$!" "$n" "$label"
printf '진행 확인: tail -f runs/%s.log  |  bash scripts/vast_status.sh %s\n' "$label" "$label"
