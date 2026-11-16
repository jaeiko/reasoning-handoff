#!/usr/bin/env bash
# Qwen3-4B x Qwen3-8B LogiQA Smoke Test (v2 config)
# 직접 실행 금지. tmux 세션을 통해 실행하세요.
# 실행: bash -o pipefail scripts/smoke_qwen3.sh 2>&1 | tee runs/smoke_check/master.log

# ── 초기화 (set -Eeuo pipefail 보다 앞: 어느 시점의 실패도 trap이 안전하게 동작) ──
LOG="$(cd "$(dirname "$0")/.." && pwd)/runs/smoke_check"  # fallback; 아래에서 덮어씀
mkdir -p "$LOG"
VRAM_PID=""

trap 'RC=$?
      printf "[TRAP] EXIT rc=%s at %s\n" "$RC" "$(date -u +%Y%m%dT%H%M%SZ)" \
        >> "${LOG}/exit_codes.txt" 2>/dev/null || true
      [ -n "$VRAM_PID" ] && kill "$VRAM_PID" 2>/dev/null || true' EXIT

set -Eeuo pipefail
export PYTHONUNBUFFERED=1

# ── 프로젝트 루트로 이동 ──
cd "$(dirname "$0")/.."
ROOT="$(pwd)"

# ── Conda 환경 확인 ──
if [[ "${CONDA_DEFAULT_ENV:-}" != "urp_qwen_smoke" && "${CONDA_DEFAULT_ENV:-}" != */urp_qwen_smoke ]]; then
  printf '[ERROR] Conda 환경 urp_qwen_smoke가 활성화되어 있지 않습니다.\n' >&2
  printf '현재 환경: %s\n' "${CONDA_DEFAULT_ENV:-UNSET}" >&2
  printf '먼저 conda activate urp_qwen_smoke 를 실행하세요.\n' >&2
  exit 1
fi

# ── 출력 디렉터리 충돌 방지 ──
BASE_OUT="runs/smoke_qwen3_logiqa"
if [ -d "$BASE_OUT" ]; then
  STAMP="$(date -u +%Y%m%dT%H%M%SZ)"
  OUT="${BASE_OUT}_${STAMP}"
  printf '[INFO] %s already exists; using %s\n' "$BASE_OUT" "$OUT"
else
  OUT="$BASE_OUT"
fi
mkdir -p "$OUT/logs"
LOG="${ROOT}/${OUT}/logs"  # fallback 경로에서 실제 경로로 업데이트

# ── 설정 ──
# v2 통제 설정: 제공 ON 32,768 토큰, finite 답변 정책(OFF는 <answer> 태그만 생성), prompt v2
CFG="configs/pilot_qwen3_4b_8b_v2.json"
DEP_PROFILE="$(bash scripts/detect_gpu_profile.sh)"
DATA="data/pilot_logiqa_2.jsonl"

printf '[%s] Smoke test started: OUT=%s\n' "$(date -u +%Y%m%dT%H%M%SZ)" "$OUT" \
  | tee -a "$LOG/exit_codes.txt"

# ── VRAM 모니터링 시작 (GPU 0 전용, 5초 간격) ──
printf 'timestamp, memory.used [MiB], memory.free [MiB]\n' > "$LOG/vram.csv"
while true; do
  nvidia-smi --id=0 --query-gpu=timestamp,memory.used,memory.free \
    --format=csv,noheader >> "$LOG/vram.csv" 2>/dev/null || true
  sleep 5
done &
VRAM_PID=$!

# ── 데이터 준비 (없을 경우 생성) ──
if [ ! -f "$DATA" ]; then
  printf '[%s] PREP: pilot_logiqa_2.jsonl 생성\n' "$(date -u +%Y%m%dT%H%M%SZ)" \
    | tee -a "$LOG/exit_codes.txt"
  python -m handoff.cli prepare --dataset logiqa \
    --partition pilot --seed 20261022 --limit 2 --output "$DATA" \
    2>&1 | tee "$LOG/prepare.log"
  printf '[%s] PREP: OK\n' "$(date -u +%Y%m%dT%H%M%SZ)" | tee -a "$LOG/exit_codes.txt"
else
  printf '[%s] PREP: %s 이미 존재, 건너뜀\n' "$(date -u +%Y%m%dT%H%M%SZ)" "$DATA" \
    | tee -a "$LOG/exit_codes.txt"
fi

# ── Step 1: pytest ──
printf '[%s] STEP 1/8: pytest\n' "$(date -u +%Y%m%dT%H%M%SZ)" | tee -a "$LOG/exit_codes.txt"
python -m pytest tests/ -x -q 2>&1 | tee "$LOG/pytest.log"
printf '[%s] STEP 1/8: pytest OK\n' "$(date -u +%Y%m%dT%H%M%SZ)" | tee -a "$LOG/exit_codes.txt"

# ── Step 2: preflight ──
printf '[%s] STEP 2/8: preflight\n' "$(date -u +%Y%m%dT%H%M%SZ)" | tee -a "$LOG/exit_codes.txt"
python -m handoff.cli preflight --config "$CFG" --dependency-profile "$DEP_PROFILE" \
  --output "$LOG/preflight.json" 2>&1 | tee "$LOG/preflight.log"
printf '[%s] STEP 2/8: preflight OK\n' "$(date -u +%Y%m%dT%H%M%SZ)" | tee -a "$LOG/exit_codes.txt"

# ── Step 3: solo ──
printf '[%s] STEP 3/8: solo\n' "$(date -u +%Y%m%dT%H%M%SZ)" | tee -a "$LOG/exit_codes.txt"
python -m handoff.cli run --config "$CFG" --data "$DATA" --output "$OUT" \
  --stage solo 2>&1 | tee "$LOG/solo.log"
printf '[%s] STEP 3/8: solo OK\n' "$(date -u +%Y%m%dT%H%M%SZ)" | tee -a "$LOG/exit_codes.txt"

# 중간 audit (solo 후): integrity만 검사, 미완료 레코드 허용
printf '[%s] AUDIT (--allow-incomplete) after solo\n' "$(date -u +%Y%m%dT%H%M%SZ)" \
  | tee -a "$LOG/exit_codes.txt"
python -m handoff.cli audit "$OUT" --allow-incomplete \
  --output "$OUT/audit_mid_solo.json" 2>&1 | tee "$LOG/audit_mid_solo.log"
printf '[%s] AUDIT (--allow-incomplete) after solo OK\n' "$(date -u +%Y%m%dT%H%M%SZ)" \
  | tee -a "$LOG/exit_codes.txt"

# ── Step 4: handoff ──
printf '[%s] STEP 4/8: handoff\n' "$(date -u +%Y%m%dT%H%M%SZ)" | tee -a "$LOG/exit_codes.txt"
python -m handoff.cli run --config "$CFG" --data "$DATA" --output "$OUT" \
  --stage handoff 2>&1 | tee "$LOG/handoff.log"
printf '[%s] STEP 4/8: handoff OK\n' "$(date -u +%Y%m%dT%H%M%SZ)" | tee -a "$LOG/exit_codes.txt"

# 중간 audit (handoff 후)
printf '[%s] AUDIT (--allow-incomplete) after handoff\n' "$(date -u +%Y%m%dT%H%M%SZ)" \
  | tee -a "$LOG/exit_codes.txt"
python -m handoff.cli audit "$OUT" --allow-incomplete \
  --output "$OUT/audit_mid_handoff.json" 2>&1 | tee "$LOG/audit_mid_handoff.log"
printf '[%s] AUDIT (--allow-incomplete) after handoff OK\n' "$(date -u +%Y%m%dT%H%M%SZ)" \
  | tee -a "$LOG/exit_codes.txt"

# ── Online 직전 VRAM 사전 검증 (하드 스톱) ──
# 보수적 임계값 (28000 MiB). 실제 필요 VRAM (~27 GB)과 일치하지 않으며,
# 사전 여유 확인용이다. 이 검사를 통과해도 OOM 가능성이 없음을 보증하지 않는다.
FREE=$(nvidia-smi --id=0 --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
FREE="${FREE// /}"  # 공백 제거
printf '[VRAM-CHECK] cuda:0 free=%s MiB (stop threshold: 28000 MiB; conservative pre-check)\n' \
  "$FREE" | tee -a "$LOG/vram_check.txt" "$LOG/exit_codes.txt"
if [ "$FREE" -lt 28000 ]; then
  printf '[ERROR] Online stage aborted: free VRAM %s MiB < 28000 MiB stop threshold\n' "$FREE" \
    | tee -a "$LOG/vram_check.txt" "$LOG/exit_codes.txt"
  exit 1
fi

# ── Step 5: online qwen3_4b->qwen3_8b ──
printf '[%s] STEP 5/8: online qwen3_4b->qwen3_8b\n' "$(date -u +%Y%m%dT%H%M%SZ)" \
  | tee -a "$LOG/exit_codes.txt"
python -m handoff.cli run --config "$CFG" --data "$DATA" --output "$OUT" \
  --stage online --provider qwen3_4b --receiver qwen3_8b \
  2>&1 | tee "$LOG/online_4b_8b.log"
printf '[%s] STEP 5/8: online qwen3_4b->qwen3_8b OK\n' "$(date -u +%Y%m%dT%H%M%SZ)" \
  | tee -a "$LOG/exit_codes.txt"

# ── Step 6: online qwen3_8b->qwen3_4b ──
printf '[%s] STEP 6/8: online qwen3_8b->qwen3_4b\n' "$(date -u +%Y%m%dT%H%M%SZ)" \
  | tee -a "$LOG/exit_codes.txt"
python -m handoff.cli run --config "$CFG" --data "$DATA" --output "$OUT" \
  --stage online --provider qwen3_8b --receiver qwen3_4b \
  2>&1 | tee "$LOG/online_8b_4b.log"
printf '[%s] STEP 6/8: online qwen3_8b->qwen3_4b OK\n' "$(date -u +%Y%m%dT%H%M%SZ)" \
  | tee -a "$LOG/exit_codes.txt"

# ── Step 7: 최종 audit (require_complete) + summarize ──
printf '[%s] STEP 7/8: final audit (require_complete)\n' "$(date -u +%Y%m%dT%H%M%SZ)" \
  | tee -a "$LOG/exit_codes.txt"
python -m handoff.cli audit "$OUT" 2>&1 | tee "$LOG/audit_final.log"
printf '[%s] STEP 7/8: final audit OK\n' "$(date -u +%Y%m%dT%H%M%SZ)" | tee -a "$LOG/exit_codes.txt"

python -m handoff.cli summarize "$OUT" 2>&1 | tee "$LOG/summarize.log"
printf '[%s] STEP 7/8: summarize OK\n' "$(date -u +%Y%m%dT%H%M%SZ)" | tee -a "$LOG/exit_codes.txt"

# ── Step 8: 레코드 수 검증 ──
printf '[%s] STEP 8/8: record count check\n' "$(date -u +%Y%m%dT%H%M%SZ)" \
  | tee -a "$LOG/exit_codes.txt"
ACTUAL=$(python -c \
  "import json; d=json.load(open('${OUT}/audit.json')); print(d['actual_records'])")
EXPECTED=$(python -c \
  "import json; d=json.load(open('${OUT}/audit.json')); print(d['expected_records'])")
printf '[RECORD-CHECK] actual=%s expected=%s\n' "$ACTUAL" "$EXPECTED" \
  | tee -a "$LOG/exit_codes.txt"
if [ "$ACTUAL" -ne "$EXPECTED" ]; then
  printf '[ERROR] record count mismatch: actual=%s expected=%s\n' "$ACTUAL" "$EXPECTED" \
    | tee -a "$LOG/exit_codes.txt"
  exit 1
fi
printf '[%s] STEP 8/8: record count OK (%s/%s)\n' \
  "$(date -u +%Y%m%dT%H%M%SZ)" "$ACTUAL" "$EXPECTED" | tee -a "$LOG/exit_codes.txt"

printf '[%s] SMOKE TEST PASSED: output=%s records=%s/%s\n' \
  "$(date -u +%Y%m%dT%H%M%SZ)" "$OUT" "$ACTUAL" "$EXPECTED" \
  | tee -a "$LOG/exit_codes.txt"
printf 'summary.json 과 audit.json 을 검토한 뒤 본실험을 명시적으로 승인하세요.\n'
