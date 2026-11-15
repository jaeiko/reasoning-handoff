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
