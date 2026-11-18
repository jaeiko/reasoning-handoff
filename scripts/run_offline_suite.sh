#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

if (( $# != 2 && $# != 4 )); then
  printf 'Usage: %s new-suite-directory gpu-lock-file [source-suite source-code]\n' "$0" >&2
  exit 2
fi
task_suite="$1"
task_lock="$2"
task_config="$PWD/configs/pilot_qwen3_4b_8b_context.json"
mkdir -p "$(dirname "$task_suite")"
mkdir "$task_suite"
finish_suite() {
  task_exit_status=$?
  trap - EXIT
  if [[ ! -f "$task_suite/suite_status.json" ]]; then
    printf '{"exit_code": %s}\n' "$task_exit_status" > "$task_suite/suite_status.json"
  fi
  exit "$task_exit_status"
}
trap finish_suite EXIT
exec 9>"$task_lock"
flock -x 9
if [[ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits)" ]]; then
  printf 'GPU is occupied by another process.\n' >&2
  exit 2
fi
export PYTHONUNBUFFERED=1 PYTORCH_ALLOC_CONF=expandable_segments:True
cp "$task_config" "$task_suite/run_config.json"
git rev-parse HEAD > "$task_suite/code_commit.txt"
printf 'dataset\titems\tplanned_records\texit_code\trun\n' > "$task_suite/results.tsv"
if (( $# == 4 )); then
  # Import every available solo, including failures, before any new GPU inference.
  for task_dataset in mmlupro aime2025 zebralogic; do
    python -m handoff.cli rebuild-solos --source "$3/$task_dataset" --source-code "$4" \
      --config "$task_config" --output "$task_suite/$task_dataset" \
      >"$task_suite/$task_dataset.prepare.log" 2>&1
  done
  python - "$task_suite" <<'PY'
import sys
from pathlib import Path
from handoff.core import read_json
from handoff.data import load_items
suite = Path(sys.argv[1])
for name, count in (("mmlupro", 70), ("aime2025", 30), ("zebralogic", 678)):
    run = suite / name
    items = load_items(run / "inputs/items.jsonl")
    if len(items) != count or any(row["dataset"] != name for row in items):
        raise ValueError("재사용 문항 수 또는 데이터셋이 다릅니다: " + name)
    if not read_json(run / "audit.json")["ok"]:
        raise ValueError("재사용 준비 검사가 실패했습니다: " + name)
PY
fi
task_failed=0
for task_spec in mmlupro:70 aime2025:30 zebralogic:678; do
  task_dataset="${task_spec%:*}"
  task_count="${task_spec#*:}"
  task_run="$task_suite/${task_dataset}"
  printf '%s\n' "$task_dataset" > "$task_suite/current_dataset.txt"
  printf 'Preparing %s (%s questions)\n' "$task_dataset" "$task_count"
  if (( $# == 4 )) || python -m handoff.cli prepare --dataset "$task_dataset" --partition pilot \
      --seed 20261022 --limit "$task_count" --output "$task_run.items.jsonl" \
      >"$task_run.prepare.log" 2>&1; then
    printf 'Commit: %s\nCode: %s\n' "$(git rev-parse HEAD)" "$PWD" > "$task_run.launch.log"
    if (( $# == 4 )); then
      bash scripts/run_rebuilt_offline.sh "$task_run" >>"$task_run.launch.log" 2>&1 &
    else
      bash scripts/run_backendai_smoke_v2.sh "$task_run" "$task_run.items.jsonl" all \
        "$task_count" "$task_config" >>"$task_run.launch.log" 2>&1 &
    fi
    task_worker=$!
    while kill -0 "$task_worker" 2>/dev/null; do
      python -m handoff.progress watch "$task_run" --once >>"$task_run.watch.log" 2>&1 || true
      if [[ -f "$task_run/manifest.json" && -f "$task_run/plan.json" ]]; then
        python -m handoff.cli audit "$task_run" --allow-incomplete \
          --output "$task_run.monitor-audit.json" >>"$task_run.watch.log" 2>&1 || true
      fi
      sleep 60
    done
    if wait "$task_worker"; then task_exit=0; else task_exit=$?; fi
    if python -m handoff.progress watch "$task_run" --once >>"$task_run.watch.log" 2>&1; then
      task_watch_exit=0
    else
      task_watch_exit=$?
    fi
    if (( task_exit == 0 && task_watch_exit != 0 )); then task_exit="$task_watch_exit"; fi
  else
    task_exit=$?
  fi
  printf '%s\t%s\t%s\t%s\t%s\n' "$task_dataset" "$task_count" "$((task_count * 14))" \
    "$task_exit" "$task_run" >> "$task_suite/results.tsv"
  if (( task_exit != 0 )); then task_failed=1; fi
  printf 'Finished %s, exit %s.\n' "$task_dataset" "$task_exit"
done
printf '{"exit_code": %s}\n' "$task_failed" > "$task_suite/suite_status.json"
exit "$task_failed"
