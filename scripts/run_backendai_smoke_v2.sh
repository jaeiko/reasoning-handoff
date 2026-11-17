#!/usr/bin/env bash
# Run the controlled MMLU-Pro pilot and publish evidence even if a command fails.
set -euo pipefail

cd "$(dirname "$0")/.."
if (( $# > 5 )); then
  printf 'Usage: %s [new-output-directory] [existing-items.jsonl|-] [solo|all|online] [pilot-items=2] [config.json]\n' "$0" >&2
  exit 2
fi
task_output="${1:-runs/mmlupro_qwen3_4b_8b_v2_$(date -u +%Y%m%dT%H%M%SZ)}"
task_data="${2:-data/mmlupro_a5000_smoke2.jsonl}"
task_stage="${3:-solo}"
task_items="${4:-2}"
task_config="${5:-configs/pilot_qwen3_4b_8b_v2.json}"
if [[ ! "$task_items" =~ ^[1-9][0-9]*$ ]]; then
  printf 'Pilot item count must be a positive integer: %s\n' "$task_items" >&2
  exit 2
fi
if [[ "$task_stage" != solo && "$task_stage" != all && "$task_stage" != online ]]; then
  printf 'Stage must be solo, all or online: %s\n' "$task_stage" >&2
  exit 2
fi
if [[ -e "$task_output" || -e "$task_output.zip" || -e "$task_output.launch.json" ]]; then
  printf 'Use a new output directory; preserving existing evidence: %s\n' "$task_output" >&2
  exit 2
fi
mkdir -p "$(dirname "$task_output")"
mkdir "$task_output"

mark_phase() {
  python -m handoff.progress mark "$task_output" "$1" "$task_stage" "$$" "${@:2}"
}

archive_evidence() {
  task_status=$?
  trap - EXIT
  mark_phase archive || true
  archive_published=no
  if printf '{"exit_code": %s}\n' "$task_status" > "$task_output/.run_status.tmp" &&
      mv "$task_output/.run_status.tmp" "$task_output/run_status.json" &&
      python -m zipfile -c "$task_output.zip.part" "$task_output" &&
      mv "$task_output.zip.part" "$task_output.zip"; then
    archive_published=yes
    printf 'Evidence ZIP: %s.zip (exit status: %s)\n' "$task_output" "$task_status"
  else
    printf 'ZIP creation failed; evidence remains in %s\n' "$task_output" >&2
    if (( task_status == 0 )); then task_status=1; fi
  fi
  mark_phase finished --exit-code "$task_status" --archive-published "$archive_published" ||
    { if (( task_status == 0 )); then task_status=1; fi; }
  exit "$task_status"
}
trap archive_evidence EXIT

mark_phase prepare
mkdir -p "$task_output/logs" "$task_output/inputs"
cp "$task_config" "$task_output/run_config.json"
if [[ -n "${HANDOFF_WAIT_PID:-}" ]]; then
  mark_phase wait_for_previous_run
  python scripts/wait_for_run.py "$HANDOFF_WAIT_PID" \
    2>&1 | tee "$task_output/logs/wait.log"
  mark_phase prepare
fi
if [[ -f "$task_data" ]]; then
  cp "$task_data" "$task_output/inputs/items.jsonl"
  if [[ -f "$task_data.meta.json" ]]; then
    cp "$task_data.meta.json" "$task_output/inputs/items.jsonl.meta.json"
  fi
elif (( $# >= 2 )) && [[ "${2:-}" != "-" ]]; then
  printf 'Requested input file does not exist: %s\n' "$task_data" \
    | tee "$task_output/logs/input-error.log" >&2
  exit 2
else
  python -m handoff.cli prepare --dataset mmlupro --partition pilot --limit "$task_items" \
    --seed 20261022 --output "$task_output/inputs/items.jsonl" \
    2>&1 | tee "$task_output/logs/prepare.log"
fi

# An explicit item count must never silently reuse a smaller smoke input.
# Older three-argument calls continue to accept their supplied input as before.
if (( $# >= 4 )); then
  python - "$task_output/inputs/items.jsonl" "$task_items" <<'PY' 2>&1 | tee "$task_output/logs/input-count.log"
import sys
from handoff.data import load_items
actual = len(load_items(sys.argv[1]))
expected = int(sys.argv[2])
if actual != expected:
    print(f'Input count mismatch: requested {expected}, found {actual}. No GPU run started.')
    raise SystemExit(2)
print(f'Input count verified: {actual}')
PY
fi

# Inside the EXIT trap, so a detection failure still leaves run_status.json and the evidence ZIP.
mark_phase gpu_profile
if ! dep_profile="$(bash "$(dirname "$0")/detect_gpu_profile.sh" \
    2>"$task_output/logs/gpu-profile.log")"; then
  cat "$task_output/logs/gpu-profile.log" >&2
  exit 1
fi
cat "$task_output/logs/gpu-profile.log" >&2
printf 'Dependency profile: %s\n' "$dep_profile" | tee -a "$task_output/logs/gpu-profile.log"
printf '{"dependency_profile": "%s"}\n' "$dep_profile" > "$task_output/environment_profile.json"

preflight_args=(--config "$task_output/run_config.json"
  --dependency-profile "$dep_profile" --output "$task_output/preflight.json")
run_args=(--config "$task_output/run_config.json" --data "$task_output/inputs/items.jsonl"
  --output "$task_output" --stage "$task_stage")
if [[ "$task_stage" == online ]]; then
  preflight_args+=(--provider qwen3_4b --receiver qwen3_8b)
  run_args+=(--both-directions)
fi
mark_phase preflight
python -m handoff.cli preflight "${preflight_args[@]}" \
  2>&1 | tee "$task_output/logs/preflight.log"
mark_phase run
python -m handoff.cli run "${run_args[@]}" \
  2>&1 | tee "$task_output/logs/solo-console.log"
mark_phase summarize
python -m handoff.cli summarize "$task_output" \
  2>&1 | tee "$task_output/logs/summary.log"
mark_phase export_review
python -m handoff.cli export-review "$task_output" \
  2>&1 | tee "$task_output/logs/review-export.log"
if [[ "$task_stage" != online ]]; then
  mark_phase check_solo
  python -m handoff.cli check-solo "$task_output" \
    2>&1 | tee "$task_output/logs/readiness.log"
fi
if [[ "$task_stage" != solo ]]; then
  mark_phase audit
  python -m handoff.cli audit "$task_output" 2>&1 | tee "$task_output/logs/audit.log"
fi
