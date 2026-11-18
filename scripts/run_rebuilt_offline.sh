#!/usr/bin/env bash
# Continue only an explicitly rebuilt run; never change the source experiment.
set -euo pipefail
cd "$(dirname "$0")/.."
if (( $# != 1 )); then
  printf 'Usage: %s rebuilt-run-directory\n' "$0" >&2
  exit 2
fi
task_run="$1"
task_config="$task_run/run_config.json"
task_data="$task_run/inputs/items.jsonl"
task_stage=all
if [[ ! -f "$task_run/solo_reuse.json" || ! -f "$task_config" || ! -f "$task_data" ]]; then
  printf 'Verified rebuilt inputs are required: %s\n' "$task_run" >&2
  exit 2
fi
mark_phase() {
  python -m handoff.progress mark "$task_run" "$1" "$task_stage" "$$" "${@:2}"
}
archive_evidence() {
  task_status=$?
  trap - EXIT
  mark_phase archive || true
  archive_published=no
  if printf '{"exit_code": %s}\n' "$task_status" > "$task_run/.run_status.tmp" &&
      mv "$task_run/.run_status.tmp" "$task_run/run_status.json" &&
      python -m zipfile -c "$task_run.zip.part" "$task_run" &&
      mv "$task_run.zip.part" "$task_run.zip"; then
    archive_published=yes
    printf 'Evidence ZIP: %s.zip (exit status: %s)\n' "$task_run" "$task_status"
  else
    if (( task_status == 0 )); then task_status=1; fi
  fi
  mark_phase finished --exit-code "$task_status" --archive-published "$archive_published" ||
    { if (( task_status == 0 )); then task_status=1; fi; }
  exit "$task_status"
}
trap archive_evidence EXIT
mkdir -p "$task_run/logs"
mark_phase gpu_profile
dep_profile="$(bash scripts/detect_gpu_profile.sh 2>"$task_run/logs/gpu-profile.log")"
mark_phase preflight
python -m handoff.cli preflight --config "$task_config" --dependency-profile "$dep_profile" \
  --output "$task_run/preflight.json" 2>&1 | tee "$task_run/logs/preflight.log"
mark_phase run
python -m handoff.cli run --config "$task_config" --data "$task_data" --output "$task_run" \
  --stage all 2>&1 | tee "$task_run/logs/solo-console.log"
mark_phase summarize
python -m handoff.cli summarize "$task_run" 2>&1 | tee "$task_run/logs/summary.log"
mark_phase export_review
python -m handoff.cli export-review "$task_run" 2>&1 | tee "$task_run/logs/review-export.log"
mark_phase check_solo
python -m handoff.cli check-solo "$task_run" 2>&1 | tee "$task_run/logs/readiness.log"
mark_phase audit
python -m handoff.cli audit "$task_run" 2>&1 | tee "$task_run/logs/audit.log"
