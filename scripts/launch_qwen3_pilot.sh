#!/usr/bin/env bash
# Source this file from git show after fetching; the current checkout stays intact.
set -euo pipefail
if (( $# > 2 )); then
  printf 'Usage: bash launch_qwen3_pilot.sh [old-experiment-PID] [revision]\n' >&2
  exit 2
fi
task_repo="$(git rev-parse --show-toplevel)"
task_revision="${2:-origin/main}"
task_commit="$(git -C "$task_repo" rev-parse --verify --end-of-options "$task_revision^{commit}")"
task_checkout="$(dirname "$task_repo")/reasoning-handoff-qwen3-${task_commit:0:12}"
task_wait="${1:-}"
if [[ -n "$task_wait" && ! "$task_wait" =~ ^[1-9][0-9]*$ ]]; then
  printf 'The wait PID must be a positive integer.\n' >&2
  exit 2
fi
# Virtual environment: HANDOFF_VENV, else the one matching the driver's CUDA, else .venv / .venv-cu128.
# run_backendai_smoke_v2.sh re-checks that the venv's torch build fits this driver.
if [[ -n "${HANDOFF_VENV:-}" ]]; then
  task_venv_candidates=("$HANDOFF_VENV")
else
  task_venv_candidates=()
  task_detect="$task_repo/scripts/detect_gpu_profile.sh"
  if [[ -f "$task_detect" ]] && task_hw_profile="$(bash "$task_detect" --hardware 2>/dev/null)"; then
    task_hw_url="$(bash "$task_detect" --index-url "$task_hw_profile")"
    task_venv_candidates+=("$task_repo/.venv-${task_hw_url##*/}")
  fi
  task_venv_candidates+=("$task_repo/.venv" "$task_repo/.venv-cu128")
fi
task_venv=""
for candidate in "${task_venv_candidates[@]}"; do
  if [[ -x "$candidate/bin/python" ]]; then task_venv="$candidate"; break; fi
done
if [[ -z "$task_venv" ]]; then
  printf 'No CUDA virtual environment found (tried: %s). Set HANDOFF_VENV.\n' \
    "${task_venv_candidates[*]}" >&2
  exit 2
fi
mkdir -p "$task_repo/runs"
# The queued shell inherits descriptor 9, holding the lock until it exits.
exec 9>"$task_repo/runs/.controlled-pilot.lock"
if ! flock -n 9; then
  printf 'A controlled pilot is already queued or running in this repository.\n' >&2
  exit 2
fi
if [[ ! -e "$task_checkout" ]]; then
  git -C "$task_repo" worktree add --detach "$task_checkout" "$task_commit"
fi
if [[ "$(git -C "$task_checkout" rev-parse HEAD)" != "$task_commit" ||
      -n "$(git -C "$task_checkout" status --porcelain --untracked-files=normal)" ]]; then
  printf 'Preserving a changed worktree; refusing to use it: %s\n' "$task_checkout" >&2
  exit 2
fi
source "$task_venv/bin/activate"
export HF_HOME="${HF_HOME:-$(dirname "$task_repo")/hf-cache}"
export PYTHONUNBUFFERED=1
export PYTHONPATH="$task_checkout/src${PYTHONPATH:+:$PYTHONPATH}"
task_output="$task_repo/runs/mmlupro_qwen3_4b_8b_v2_$(date -u +%Y%m%dT%H%M%SZ)"
task_data="$task_repo/data/mmlupro_a5000_smoke2.jsonl"
if [[ ! -f "$task_data" ]]; then task_data=-; fi
mkdir -p "$task_repo/runs"
if [[ -e "$task_output" || -e "$task_output.launch.log" || -e "$task_output.zip" ]]; then
  printf 'Output already exists: %s\n' "$task_output" >&2
  exit 2
fi
HANDOFF_WAIT_PID="$task_wait" nohup bash "$task_checkout/scripts/run_backendai_smoke_v2.sh" \
  "$task_output" "$task_data" all >"$task_output.launch.log" 2>&1 < /dev/null &
printf 'PID: %s\nCommit: %s\nCode: %s\nResults: %s\nWait for PID: %s\n' \
  "$!" "$task_commit" "$task_checkout" "$task_output" "${task_wait:-none}"
printf 'Models: Qwen3-4B <-> Qwen3-8B; MMLU-Pro pilot; solo + gated handoff/SELF.\n'
