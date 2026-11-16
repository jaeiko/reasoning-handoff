#!/usr/bin/env bash
# Source this file from git show after fetching; the current checkout stays intact.
set -euo pipefail
if (( $# > 4 )); then
  printf 'Usage: bash launch_qwen3_pilot.sh [old-experiment-PID] [revision] [pilot-items=2] [all|online]\n' >&2
  exit 2
fi
task_stage="${4:-all}"
if [[ "$task_stage" != all && "$task_stage" != online ]]; then
  printf 'Stage must be all or online: %s\n' "$task_stage" >&2
  exit 2
fi
task_items="${3:-2}"
if [[ ! "$task_items" =~ ^[1-9][0-9]*$ ]]; then
  printf 'Pilot item count must be a positive integer.\n' >&2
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
# Python environment (venv or conda prefix): HANDOFF_VENV, else the one named for the
# driver's CUDA, else .venv / .venv-cu128. A candidate is used only if its torch is a CUDA
# build this driver can run (detect_gpu_profile.sh), so a CPU-only or torch-less env is skipped.
task_detect="$task_checkout/scripts/detect_gpu_profile.sh"
if [[ -n "${HANDOFF_VENV:-}" ]]; then
  task_venv_candidates=("$HANDOFF_VENV")
else
  task_venv_candidates=()
  if [[ -n "${VIRTUAL_ENV:-}" ]]; then task_venv_candidates+=("$VIRTUAL_ENV"); fi
  if [[ -n "${CONDA_DEFAULT_ENV:-}" && "${CONDA_DEFAULT_ENV:-}" != base && -n "${CONDA_PREFIX:-}" ]]; then
    task_venv_candidates+=("$CONDA_PREFIX")
  fi
  if [[ -f "$task_detect" ]] && task_hw_profile="$(bash "$task_detect" --hardware 2>/dev/null)"; then
    task_hw_url="$(bash "$task_detect" --index-url "$task_hw_profile")"
    task_venv_candidates+=("$task_repo/.venv-${task_hw_url##*/}")
  fi
  task_venv_candidates+=("$task_repo/.venv" "$task_repo/.venv-cu128")
fi
task_env_usable() {
  [[ -x "$1/bin/python" ]] || return 1
  if [[ -f "$task_detect" ]]; then
    PATH="$1/bin:$PATH" bash "$task_detect" >/dev/null 2>&1
  else
    "$1/bin/python" -c 'import sys, torch; sys.exit(0 if torch.version.cuda else 1)' \
      >/dev/null 2>&1
  fi
}
task_venv=""
for candidate in "${task_venv_candidates[@]}"; do
  if task_env_usable "$candidate"; then task_venv="$candidate"; break; fi
done
if [[ -z "$task_venv" ]]; then
  printf 'No environment with a driver-compatible CUDA torch (tried: %s). Set HANDOFF_VENV.\n' \
    "${task_venv_candidates[*]}" >&2
  exit 2
fi
if [[ -f "$task_venv/bin/activate" ]]; then
  source "$task_venv/bin/activate"
else
  export PATH="$task_venv/bin:$PATH"  # conda prefix without a venv-style activate script
fi
export HF_HOME="${HF_HOME:-$(dirname "$task_repo")/hf-cache}"
export PYTHONUNBUFFERED=1
export PYTHONPATH="$task_checkout/src${PYTHONPATH:+:$PYTHONPATH}"
task_label=mmlupro_qwen3_4b_8b_v2
task_data=-
if [[ "$task_stage" == online ]]; then
  task_label+="_online_pilot${task_items}"
elif [[ "$task_items" == 2 ]]; then
  if [[ -f "$task_repo/data/mmlupro_a5000_smoke2.jsonl" ]]; then
    task_data="$task_repo/data/mmlupro_a5000_smoke2.jsonl"
  fi
else
  task_label+="_pilot${task_items}"
fi
task_output="$task_repo/runs/${task_label}_$(date -u +%Y%m%dT%H%M%SZ)"
mkdir -p "$task_repo/runs"
if [[ -e "$task_output" || -e "$task_output.launch.log" || -e "$task_output.zip" ||
      -e "$task_output.launch.json" ]]; then
  printf 'Output already exists: %s\n' "$task_output" >&2
  exit 2
fi
printf 'Commit: %s\nCode: %s\n' "$task_commit" "$task_checkout" >"$task_output.launch.log"
HANDOFF_WAIT_PID="$task_wait" nohup bash "$task_checkout/scripts/run_backendai_smoke_v2.sh" \
  "$task_output" "$task_data" "$task_stage" "$task_items" >>"$task_output.launch.log" 2>&1 < /dev/null &
printf 'PID: %s\nCommit: %s\nCode: %s\nResults: %s\nWait for PID: %s\n' \
  "$!" "$task_commit" "$task_checkout" "$task_output" "${task_wait:-none}"
printf 'Models: Qwen3-4B <-> Qwen3-8B; MMLU-Pro pilot; stage: %s.\n' "$task_stage"
printf 'Items: %s (fixed validation split and selection seed 20261022).\n' "$task_items"
if [[ -f "$task_checkout/src/handoff/progress.py" ]]; then
  printf 'Watch: PYTHONPATH=%q %q -m handoff.progress watch %q\n' \
    "$task_checkout/src" "$task_venv/bin/python" "$task_output"
fi
