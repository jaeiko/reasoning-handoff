#!/bin/bash
# The queue of one model for followup_run.py: the missing control, then GPQA-Diamond. Saved records are skipped, so a
# stage that stopped is started again where it was. The two models run side by side, one per GPU.
#   setsid nohup bash review-1213/followup_queue.sh qwen3_4b > followup-1227-qwen3_4b.log 2>&1 < /dev/null &
set -u
model=$1
cd "$(dirname "$0")"
unset CUDA_VISIBLE_DEVICES  # both GPUs have to be visible: the 4B is on cuda:0, the 8B on cuda:1
export HF_HUB_OFFLINE=1
python=${PYTHON:-/home/work/urp-trade-off/reasoning-handoff/.venv-cu128/bin/python}
for part in control gpqa; do
  for attempt in 1 2 3 4 5; do
    echo "$(date -u +%FT%TZ) $model $part attempt $attempt"
    if "$python" -u followup_run.py run "$model" "$part"; then
      grep -q completed_with_failures "followup-1227/$model/status.json" || break  # ask the failed requests again
    fi
    sleep 60
  done
done
echo "$(date -u +%FT%TZ) $model queue finished"
