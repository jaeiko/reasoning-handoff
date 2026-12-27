#!/bin/bash
# Waits for followup_queue.sh of the same model (PID in $2), then finishes anything it left and runs followup_more.py.
# Made to run unattended for weeks: saved records are skipped, and a stage that stopped is started again.
#   setsid nohup bash followup_queue_more.sh qwen3_4b <pid> > followup-more-1227-qwen3_4b.log 2>&1 < /dev/null &
set -u
model=$1
before=$2
cd "$(dirname "$0")"
unset CUDA_VISIBLE_DEVICES
export HF_HUB_OFFLINE=1
python=${PYTHON:-/home/work/urp-trade-off/reasoning-handoff/.venv-cu128/bin/python}

again() {  # again <status file> <command...>: up to 30 starts; a run that ended with failed requests gets one more
  local status=$1 asked=0
  shift
  for attempt in $(seq 30); do
    echo "$(date -u +%FT%TZ) $* attempt $attempt"
    if "$python" -u "$@"; then
      grep -q completed_with_failures "$status" || return 0
      [ $asked = 1 ] && return 0
      asked=1
    fi
    sleep 300
  done
}

while kill -0 "$before" 2>/dev/null; do sleep 60; done
again "followup-1227/$model/status.json" followup_run.py run "$model" control
again "followup-1227/$model/status.json" followup_run.py run "$model" gpqa
again "followup-more-1227/$model/status.json" followup_more.py run "$model"
echo "$(date -u +%FT%TZ) $model queue finished"
