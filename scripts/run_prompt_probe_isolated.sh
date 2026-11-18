#!/usr/bin/env bash
# One bounded diagnosis on a different GPU; no shared benchmark launcher/lock changes.
set -euo pipefail
cd "$(dirname "$0")/.."
if (( $# != 2 )); then
  printf 'Usage: %s evidence-directory new-output-directory\n' "$0" >&2
  exit 2
fi
probe_evidence="$1"
probe_output="$2"
if [[ -e "$probe_output" ]]; then
  printf 'Refusing to overwrite an existing output: %s\n' "$probe_output" >&2
  exit 2
fi
finish_probe() {
  probe_status=$?
  trap - EXIT
  if [[ -f "$probe_output/plan.json" ]]; then
    python -m handoff.prompt_probe summarize "$probe_output" >"$probe_output/summary-console.log" || true
    printf '{"exit_code":%s,"timeout_seconds":3600}\n' "$probe_status" \
      >"$probe_output/launcher_status.json"
  fi
  exit "$probe_status"
}
trap finish_probe EXIT
python -m handoff.prompt_probe prepare --cases "$probe_evidence/cases.json" \
  --protection "$probe_evidence/protection_before.json" --output "$probe_output"
timeout --signal=TERM --kill-after=30s 3600 python -m handoff.prompt_probe run "$probe_output" \
  >"$probe_output/probe-console.log" 2>&1
