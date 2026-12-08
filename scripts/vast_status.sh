#!/usr/bin/env bash
# Progress of a pipeline started by vast_run.sh.
# Usage: bash scripts/vast_status.sh [label]
set -uo pipefail
cd "$(dirname "$0")/.."

label="${1:-vast_qwen3_4b_8b_logiqa100_fg}"
for part in all offline online; do
  pidfile="runs/${label}.${part}.pid"
  [[ -f "$pidfile" ]] || continue
  log="runs/${label}.${part}.log"
  [[ "$part" == all ]] && log="runs/${label}.log"
  if kill -0 "$(cat "$pidfile")" 2>/dev/null; then state="실행 중"; else state="종료"; fi
  printf '[%s] %s (pid %s)\n' "$part" "$state" "$(cat "$pidfile")"
  grep -E '^=== ' "$log" 2>/dev/null | tail -2 | sed 's/^/    /'
done
for part in offline online; do
  dir="runs/${label}_${part}"
  [[ -d "$dir/records" ]] || continue
  done_n=$(find "$dir/records" -name '*.json' | wc -l)
  planned=$(python3 -c 'import json,sys; print(len(json.load(open(sys.argv[1]))["cases"]))' \
    "$dir/plan.json" 2>/dev/null || echo '?')
  printf '%s: 기록 %s / 계획 %s\n' "$part" "$done_n" "$planned"
done
nvidia-smi --query-gpu=index,utilization.gpu,memory.used,memory.total --format=csv,noheader
