# 실행 중인 오프라인 실험의 운영 감시

`scripts/watch_offline_health.py`는 생성과 독립된 프로세스에서 기존 기록을 읽는다. 실험 코드·설정·원기록은 고정한 채, 실행 폴더 바깥의 suite 루트에 `health.json`을 원자적으로 갱신한다. 주기마다 저장 건수, 빈 풀이·미완결, 상한 도달, 답변 형식 실패, 메모리 오류와 예외, 수신 thinking 설정, 제공·수신 생성 시간의 누락을 검사한다. 실험 커밋, 소스 해시, 설정, 데이터 해시, 모델 revision, 문항 수·계획 수, allocator도 대조한다. 새 기록과 변경된 기록만 다시 읽는다.

```bash
nohup python scripts/watch_offline_health.py "$suite" \
  --experiment-code "$pinned_experiment_code" --suite-pid "$suite_pid" \
  --interval 60 > "$suite/health.log" 2>&1 </dev/null &
```

`--experiment-code`에는 실제 GPU 실험이 사용하는 별도 고정 worktree를 지정한다. 감시 코드의 버전과 실험 코드의 버전은 각각 기록하고, 진행 중인 실험의 소스나 설정을 교체하지 않는다. `--suite-pid`는 `run_offline_suite.sh` 프로세스의 PID다. Linux `/proc`에서 명령과 시작 시각을 함께 확인해 PID 재사용을 구분한다. `--once`는 현재 상태를 한 번 검사한다.

`alerts`는 코드·기록 불일치, 비용·thinking 설정 누락, 실행 예외 등 운영 문제다. 빈 풀이·상한 도달 같은 모델 실패는 `sample_failures_present`, 각 dataset의 `failure_counts`, `trace_status`에 별도로 남긴다. `alerts=[]`만으로 모든 문항이 성공했다고 해석하지 않는다. 부분 원문 검수의 최신 시각과 검사 건수도 함께 확인한다. 최종 완료와 ZIP 일치는 기존 `.progress.json`과 종료 검수가 담당한다. 감시 결과는 파일과 표준출력에 저장한다.

연구 목표는 같은 문항의 단독 ON/OFF와 양방향 이식에서 정확도·전체 생성 시간·토큰을 비교하는 것이다. 제공 모델 전체 풀이를 만든 오프라인 비용을 포함하며, 온라인 요청 지연은 별도 실험으로 구분한다. 실패 문항도 원기록과 전체 예정 분모에 남긴다.

[11월 13일 교수님 회의록](https://app.notion.com/p/11-13-URP-412f4466469e80fea2b6e5fc675a4f42)의 지침에 따라, 미완결 원문에서 반복 오류 여부를 검토하고, 정답이 포함된 전달문은 의미 검토와 제외 사유를 기록한 뒤 부분 추론 효과 분석에서 제외해야 한다. 자동 표면 일치나 운영 검수 통과를 의미 검토 완료·성능 개선으로 해석하지 않는다. seed 1개와 개발 문항의 결과는 최종 평가 전에 정확도 허용 하락폭과 주 비교를 고정하는 자료로 사용한다.
