#!/usr/bin/env bash
# LogiQA pilot end to end: fixed items -> solo -> handoff [-> handoff_fg] -> online (both directions) -> audit/summary
# -> exposure judgment candidates (v6 detector output only; judging happens offline).
# Usage: bash scripts/run_logiqa_pipeline.sh <config.json> <label> [items=10] [part=all|offline|online]
# offline (solo -> handoff) and online write separate run folders and do not depend on each other,
# so two GPUs can run the two parts at once (see scripts/vast_run.sh).
# Re-running with the same label continues: saved records are skipped. The run fingerprint includes
# the GPU, so a new machine (e.g. a new Colab VM or Vast.ai instance) needs a new label.
set -uo pipefail
cd "$(dirname "$0")/.."

config="${1:?config.json required}"
label="${2:?label required}"
n="${3:-10}"
part="${4:-all}"
if [[ ! "$label" =~ ^[a-zA-Z0-9_-]+$ || ! "$n" =~ ^[1-9][0-9]*$ || ! "$part" =~ ^(all|offline|online)$ ]]; then
  echo 'Usage: run_logiqa_pipeline.sh <config.json> <label> [items] [all|offline|online]' >&2
  exit 2
fi
py="${PYTHON:-python}"
data="data/pilot_logiqa_${n}.jsonl"
offline="runs/${label}_offline"
online="runs/${label}_online"
log="runs/${label}.log"
if [[ "$part" != all ]]; then log="runs/${label}.${part}.log"; fi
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

# This study is fixed to exposure detector v6; stop before any generation otherwise.
if ! "$py" -c 'from handoff.exposure import DETECTOR_VERSION as v; raise SystemExit(v != 6)'; then
  echo '=== FAILED: exposure detector is not v6' | tee -a "$log"
  exit 1
fi
if [[ ! -f "$data" ]]; then
  # Same selection as the server pilot: the first n of the seeded dev-split order.
  step prepare --dataset logiqa --partition pilot --seed 20261022 --limit "$n" --output "$data"
fi
dirs=()
if [[ "$part" != online ]]; then
  step run --config "$config" --data "$data" --output "$offline" --stage solo
  step run --config "$config" --data "$data" --output "$offline" --stage handoff
  # Receiver free generation on the very same saved donor cuts (handoff_fg / self_fg).
  if "$py" -c 'import json,sys; raise SystemExit(not json.load(open(sys.argv[1])).get("receiver_free_generation"))' "$config"; then
    step run --config "$config" --data "$data" --output "$offline" --stage handoff_fg
  fi
  dirs+=("$offline")
fi
if [[ "$part" != offline ]]; then
  step run --config "$config" --data "$data" --output "$online" --stage online --both-directions
  dirs+=("$online")
fi
for dir in "${dirs[@]}"; do
  step audit "$dir"
  step summarize "$dir"
  step export-candidates "$dir"
  step conditional-accuracy "$dir"
done
printf '=== DONE %s\n' "$(date -u +%FT%TZ)" | tee -a "$log"
