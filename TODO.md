# 남은 작업

## 1. GPU 프로세스 확인

```bash
ps -o pid,user,lstart,command -p 3159786,3160486
```

내 프로세스가 아니면 재준에게 공용 서비스인지 확인 후 진행.

---

## 2. receiver_max_new_tokens=2048 파일럿 실행

GPU가 비면 순서대로 실행한다. handoff는 solo가 끝난 뒤에 실행해야 한다.

```bash
bash scripts/run_pilot.sh smoke   configs/pilot_qwen35_r2048.json qwen35_r2048
bash scripts/run_pilot.sh solo    configs/pilot_qwen35_r2048.json qwen35_r2048
bash scripts/run_pilot.sh handoff configs/pilot_qwen35_r2048.json qwen35_r2048
bash scripts/run_pilot.sh online  configs/pilot_qwen35_r2048.json qwen35_r2048
```

결과 위치:
- `runs/qwen35_r2048_logiqa_smoke/`
- `runs/qwen35_r2048_logiqa_offline/`
- `runs/qwen35_r2048_logiqa_online/`

---

## 3. 결과 확인 후 노션 업데이트

실행 완료 후 아래를 확인한다.

- [ ] 형식 오류(`answer_format_failures`) 감소 여부 — 특히 qwen35_4b solo_off, qwen3_8b solo_off
- [ ] `generation_length_limit_count` 감소 여부
- [ ] `invalid_source` 건수 변화 (solo_on 미완결 건은 receiver 예산과 무관하므로 유지될 수 있음)
- [ ] S→L / L→S 정확도 변화

확인 후 노션 페이지에 결과 삽입 요청.

---

## 4. Qwen3-4B ↔ 8B v2 LogiQA 파일럿 검토 (2026-11-16 실행분)

smoke → solo → handoff → online 완료. 268/268 기록, audit 통과, 오류·OOM·길이 상한·출력 형식 위반 0건.
본실험 승인 전에 아래를 검토한다.

결과 위치:
- `runs/qwen3_4b_8b_v2_logiqa_smoke/` (2문항, 28건)
- `runs/qwen3_4b_8b_v2_logiqa_offline/` (solo+handoff, 10문항, 140건)
- `runs/qwen3_4b_8b_v2_logiqa_online/` (10문항, 100건)

### 4-1. solo_on 반복 신호 (우선)

`repetition_detected`가 solo_on에서만 대량 발생: offline 17/20, online 17/20, smoke 4/4. 다른 조건은 0건.
반복 구간은 출력의 2~5%, 반복 횟수 3~5회(최대 9회), 길이 상한 도달 0건이라 루프보다는 재진술로 추정되지만 원문 미확인.

- [ ] `records/*.json`의 `generation` 원문에서 `repetition_start_char` 위치 확인 — 루프인지, 선택지·전제 재진술인지
- [ ] 최대 반복 사례 우선: offline `logiqa/dev/9133` qwen3_8b (9회), `logiqa/dev/7303` qwen3_8b (5회)
- [ ] 재진술이면 탐지 기준(`core.detect_repetition`, min_span=20·min_count=3)이 ON 추론에 과민한지 판단
- [ ] 실제 루프면 ON 샘플링(presence_penalty 등) 조정 필요 여부 검토

### 4-2. 전달 trace의 정답 노출

handoff/self에서 `gold_surface_match_count`가 ratio·budget이 클수록 증가 (offline ratio 1.0: 8~9/10, online budget 1024: 5~8/10).
`exposure_unresolved_count`도 ratio 0.25에서 최대 10/10.

- [ ] `trace_review.csv`로 노출 판정 샘플 수동 확인 (정답 표면 일치 vs 실제 결론 노출)
- [ ] `exposure_unresolved` 건 분류 — 판정 불가 원인 확인
- [ ] 노출 제외 정확도(`accuracy_excluding_gold_surface_match`)를 주 지표로 쓸지 결정 (ratio 1.0은 제외 후 n=0~2라 해석 불가)

### 4-3. 기타 확인

- [ ] online solo_on의 `trace_complete_count`가 0 (offline solo_on은 10/10) — 집계 누락인지 실제 미완결인지 확인
- [ ] solo_on 출력 길이: 1000토큰 초과 4B 4/10, 8B 6/10 — 본실험 시간 추정에 반영
- [ ] 정답률 0.6~0.7은 10문항·seed 1개(17) 결과라 조건 간 비교 불가 — 본실험 문항 수·seed 확인

### 4-4. 정리 후

- [ ] 검토 결과를 팀장에게 공유하고 본실험 진행 여부 결정
