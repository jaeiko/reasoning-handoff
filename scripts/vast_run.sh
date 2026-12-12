#!/usr/bin/env bash
# Start the LogiQA pipeline in the background so it survives an SSH disconnect.
# With 2+ GPUs visible, GPU 0 runs the offline part (solo -> handoff) and GPU 1 the online part
# at the same time; with one GPU both parts run in sequence.
# Usage: bash scripts/vast_run.sh [items=100] [label] [config.json]
# Re-run the same command to resume after a crash. Keep the same GPU split on resume:
# the run fingerprint includes the GPU.
set -euo pipefail
cd "$(dirname "$0")/.."

n="${1:-100}"
label="${2:-vast_qwen3_4b_8b_logiqa${n}_fg}"
# Default: force answer plus receiver free generation (handoff_fg / self_fg) offline.
config="${3:-configs/pilot_qwen3_4b_8b_v2_fg.json}"
export HF_HOME="${HF_HOME:-/workspace/.hf}"
mkdir -p runs data
# shellcheck disable=SC1091
source .venv/bin/activate

gpus=$(nvidia-smi --query-gpu=index --format=csv,noheader | wc -l)
if (( gpus >= 2 )); then
  parts=(offline online)
else
  parts=(all)
fi

data="data/pilot_logiqa_${n}.jsonl"
if [[ ! -f "$data" ]]; then
  # Prepare once here so the two parts never race on the same data file.
  python -m handoff.cli prepare --dataset logiqa --partition pilot --seed 20261022 \
    --limit "$n" --output "$data"
fi

for i in "${!parts[@]}"; do
  part="${parts[$i]}"
  pidfile="runs/${label}.${part}.pid"
  if [[ -f "$pidfile" ]] && kill -0 "$(cat "$pidfile")" 2>/dev/null; then
    printf '%s: 이미 실행 중 (pid %s)\n' "$part" "$(cat "$pidfile")"
    continue
  fi
  CUDA_VISIBLE_DEVICES="$i" setsid nohup bash scripts/run_logiqa_pipeline.sh \
    "$config" "$label" "$n" "$part" > "runs/${label}.${part}.nohup" 2>&1 < /dev/null &
  echo $! > "$pidfile"
  printf '%s: 시작 (GPU %s, pid %s)\n' "$part" "$i" "$!"
done
log="runs/${label}.log"
(( gpus >= 2 )) && log="runs/${label}.offline.log, runs/${label}.online.log"
printf '진행 확인: bash scripts/vast_status.sh %s   로그: %s\n' "$label" "$log"
