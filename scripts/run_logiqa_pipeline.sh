#!/usr/bin/env bash
# LogiQA pilot end to end: fixed items -> solo -> handoff -> online (both directions) -> audit/summary
# -> exposure judgment candidates (v6 detector output only; judging happens offline).
# Usage: bash scripts/run_logiqa_pipeline.sh <config.json> <label> [items=10]
# Re-running with the same label continues: saved records are skipped. The run fingerprint includes
# the GPU, so a new machine (e.g. a new Colab VM or Vast.ai instance) needs a new label.
set -uo pipefail
cd "$(dirname "$0")/.."

config="${1:?config.json required}"
label="${2:?label required}"
n="${3:-10}"
if [[ ! "$label" =~ ^[a-zA-Z0-9_-]+$ || ! "$n" =~ ^[1-9][0-9]*$ ]]; then
  printf 'Usage: run_logiqa_pipeline.sh <config.json> <label> [items]\n' >&2
  exit 2
fi
py="${PYTHON:-python}"
data="data/pilot_logiqa_${n}.jsonl"
offline="runs/${label}_offline"
online="runs/${label}_online"
log="runs/${label}.log"
mkdir -p runs data
export PYTHONUNBUFFERED=1

step() {
  printf '=== %s %s\n' "$(date -u +%FT%TZ)" "$*" | tee -a "$log"
  "$py" -m handoff.cli "$@" 2>&1 | tee -a "$log"
  local status=${PIPESTATUS[0]}
  if (( status != 0 )); then
    printf '=== FAILED (%s): %s\n' "$status" "$*" | tee -a "$log"
    exit "$status"
  fi
}

if [[ ! -f "$data" ]]; then
  # Same selection as the server pilot: the first n of the seeded dev-split order.
  step prepare --dataset logiqa --partition pilot --seed 20261022 --limit "$n" --output "$data"
fi
step run --config "$config" --data "$data" --output "$offline" --stage solo
step run --config "$config" --data "$data" --output "$offline" --stage handoff
step run --config "$config" --data "$data" --output "$online" --stage online --both-directions
step audit "$offline"
step audit "$online"
step summarize "$offline"
step summarize "$online"
step export-candidates "$offline"
step export-candidates "$online"
step conditional-accuracy "$offline"
step conditional-accuracy "$online"
printf '=== DONE %s\n' "$(date -u +%FT%TZ)" | tee -a "$log"
