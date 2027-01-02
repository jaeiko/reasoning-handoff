#!/bin/bash
# Waits for followup_queue_more.sh on the same card (PID in $3), then runs small_receivers.py for one receiver:
# one question in its own store first, and all 70 only if that one finished without a failed request.
#   setsid nohup bash small_receivers_queue.sh qwen3_0_6b cuda:0 <pid> > small-receivers-qwen3_0_6b.log 2>&1 < /dev/null &
set -u
model=$1
device=$2
before=$3
cd "$(dirname "$0")"
unset CUDA_VISIBLE_DEVICES
export HF_HUB_OFFLINE=1
python=${PYTHON:-/home/work/urp-trade-off/reasoning-handoff/.venv-cu128/bin/python}
say() { echo "$(date -u +%FT%TZ) $model $*"; }

while kill -0 "$before" 2>/dev/null; do sleep 60; done
say "one question"
"$python" -u small_receivers.py run "$model" "$device" --count 1 --store small-receivers-try \
  && grep -Eq '"(state|status)": *"completed"' "small-receivers-try/$model/status.json" \
  || { say "stopped: the one question did not finish cleanly, nothing else was run"; exit 1; }
for attempt in 1 2 3; do  # saved records are skipped
  say "70 questions, attempt $attempt"
  "$python" -u small_receivers.py run "$model" "$device" && { say "finished"; exit 0; }
  sleep 300
done
say "stopped after three attempts"
exit 1
