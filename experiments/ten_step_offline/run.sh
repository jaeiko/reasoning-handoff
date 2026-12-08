#!/usr/bin/env bash
# Offline ten-step handoff, one dataset per call:
#   fixed items -> solo (solo_steps, solo_on, solo_off) -> receive (force) -> receive_fg -> audit/summary
# Usage: bash experiments/ten_step_offline/run.sh <logiqa|zebralogic> [items=100] [label] [config]
# Re-running with the same label continues: saved records are skipped. The run fingerprint
# includes the GPU and these experiment files, so a new machine or code change needs a new label.
# Two GPUs: CUDA_VISIBLE_DEVICES=0 bash .../run.sh logiqa & CUDA_VISIBLE_DEVICES=1 bash .../run.sh zebralogic
set -uo pipefail
cd "$(dirname "$0")/../.."

dataset="${1:?logiqa or zebralogic}"
n="${2:-100}"
label="${3:-ten_step_qwen3_4b_8b_${dataset}${n}}"
config="${4:-experiments/ten_step_offline/config_qwen3_4b_8b.json}"
if [[ ! "$dataset" =~ ^(logiqa|zebralogic)$ || ! "$n" =~ ^[1-9][0-9]*$ || ! "$label" =~ ^[a-zA-Z0-9_-]+$ ]]; then
  echo 'Usage: run.sh <logiqa|zebralogic> [items] [label] [config]' >&2
  exit 2
fi
py="${PYTHON:-python}"
export PYTHONPATH="src${PYTHONPATH:+:$PYTHONPATH}" PYTHONUNBUFFERED=1
data="data/pilot_${dataset}_${n}.jsonl"
out="runs/${label}"
log="runs/${label}.log"
study="experiments/ten_step_offline/study.py"
mkdir -p runs data

step() {
  printf '=== %s %s\n' "$(date -u +%FT%TZ)" "$*" | tee -a "$log"
  "$py" "$@" 2>&1 | tee -a "$log"
  local status=${PIPESTATUS[0]}
  if (( status != 0 )); then
    printf '=== FAILED (%s): %s\n' "$status" "$*" | tee -a "$log"
    exit "$status"
  fi
}

if ! "$py" -c 'from handoff.exposure import DETECTOR_VERSION as v; raise SystemExit(v != 6)'; then
  echo '=== FAILED: exposure detector is not v6' | tee -a "$log"
  exit 1
fi
if [[ ! -f "$data" ]]; then
  # Same selection rule as the LogiQA pilot (seeded pilot partition, first n).
  step -m handoff.cli prepare --dataset "$dataset" --partition pilot --seed 20261022 --limit "$n" --output "$data"
fi
step "$study" run --config "$config" --data "$data" --output "$out" --stage solo
step "$study" run --config "$config" --data "$data" --output "$out" --stage receive
step "$study" run --config "$config" --data "$data" --output "$out" --stage receive_fg
step "$study" audit "$out"
step "$study" summarize "$out"
printf '=== DONE %s\n' "$(date -u +%FT%TZ)" | tee -a "$log"
