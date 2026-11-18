#!/usr/bin/env bash
# Run only this script's clean, pinned checkout; never change another checkout.
set -euo pipefail
if [[ $# != 5 ]]; then
  echo 'Usage: run_full_prompt_validation.sh RESULT_REPO REVISION FROZEN_INPUTS NEW_OUTPUT SESSION_NAME' >&2
  exit 2
fi
repo=$1
revision=$2
inputs=$3
output=$4
session_name=$5
code=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
if [[ "$(git -C "$code" rev-parse HEAD)" != "$revision" || -n "$(git -C "$code" status --porcelain)" ]]; then
  echo '고정한 버전의 깨끗한 코드가 아닙니다.' >&2
  exit 1
fi
if [[ ${BACKENDAI_SESSION_NAME:-} != "$session_name" || -e "$output" ]]; then
  echo '지정한 새 세션이 아니거나 출력 경로가 이미 있습니다.' >&2
  exit 1
fi
export PATH="$repo/.venv-cu128/bin:$PATH"
export PYTHONPATH="$code/src"
export HF_HOME="$(dirname -- "$repo")/hf-cache"
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false HF_ENABLE_PARALLEL_LOADING=false
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
export PYTORCH_ALLOC_CONF=expandable_segments:True
exec 9>"$repo/runs/.controlled-pilot.lock"
flock -n 9 || { echo '다른 실험이 실행 잠금을 사용 중입니다.' >&2; exit 1; }
cd -- "$code"
python -m handoff.full_validation prepare --inputs "$inputs" \
  --config "$code/configs/pilot_qwen3_4b_8b_prompt_v3.json" \
  --output "$output" --session-name "$session_name"
finish() {
  result=$?
  trap - EXIT
  set +e
  python - "$output" "$result" <<'PY'
import json, sys, tarfile
from datetime import datetime, timezone
from pathlib import Path
root, result = Path(sys.argv[1]), int(sys.argv[2])
status = {"exit_code": result, "finished_at_utc": datetime.now(timezone.utc).isoformat(),
          "partial_and_failed_records_preserved": True}
(root / "launcher_status.json").write_text(json.dumps(status, indent=2) + "\n")
try:
    with tarfile.open(str(root) + ".tar.gz", "x:gz") as archive:
        archive.add(root, arcname=root.name)
except Exception as error:
    (root / "archive_error.txt").write_text(repr(error) + "\n")
    raise
PY
  archive_result=$?
  if [[ $result == 0 && $archive_result != 0 ]]; then result=$archive_result; fi
  exit "$result"
}
trap finish EXIT
python -m handoff.full_validation run "$output"
