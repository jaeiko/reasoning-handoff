# 오프라인 전체 재실행

`configs/pilot_qwen3_4b_8b_context.json`은 Qwen3-4B와 Qwen3-8B의 고정 revision, BF16, 생성 seed 17, 선정 seed 20261022를 사용한다. MMLU-Pro validation 70문항, AIME 2025 30문항, ZebraLogic 개발 분할 678문항을 차례로 측정한다. 계획 기록은 각각 980건, 420건, 9,492건이다.

단독 ON/OFF, 양방향 25/50/75/100% 전달, 자기 풀이 50% 재입력을 같은 문항에서 비교한다. 같은 수신 모델의 단독 ON과 OFF를 모두 대조군으로 쓴다. 빈 풀이, 출력 상한, 형식 실패는 해당 기록에 보존하며, 전달할 풀이가 없는 조건은 `invalid_source`로 기록하고 전체 예정 문항의 정확도에 포함한다. 파일 누락이나 원문·기록 불일치는 전체 검수 실패로 처리한다.

출력 상한 40,960은 요청별로 실제 모델의 컨텍스트 한도에서 입력 토큰 수를 뺀 값까지 조정한다. 요청 상한, 적용 상한, 입력 길이, 모델의 한도를 각 생성 기록에 남긴다. 반복 탐지 신호만으로 재생성하거나 유리한 문항만 남기지 않는다. 모델의 긴 문맥 확장이나 샘플링 변경은 새 실험 조건으로 기록한다.

1,024토큰보다 긴 입력은 Transformers의 `prefill_chunk_size=1024`로 전체 입력을 순서대로 처리한다. `generation_seconds`는 모든 입력 구간의 처리를 포함한다. 긴 입력의 `first_forward_seconds`는 첫 구간의 연산 시간이므로 전체 입력 처리 시간으로 해석하지 않는다.

전체 재실행은 `PYTORCH_ALLOC_CONF=expandable_segments:True`를 사용해 긴 입력의 캐시 증가에서 생기는 GPU 메모리 조각화를 줄인다. 이 환경값을 실행 manifest에 기록한다.

이전 실패한 실행의 폴더·ZIP과 재시작 사유를 보존한다. 고정 커밋의 별도 worktree와 새 결과 폴더를 만들고 학교 GPU의 기존 가상환경과 캐시를 사용한다.

```bash
bash scripts/run_offline_suite.sh /absolute/path/to/new-suite /absolute/path/to/runs/.controlled-pilot.lock
```

실행마다 60초 간격의 `.progress.txt`, `.progress.json`, `.watch.log`가 갱신된다. `current_dataset.txt`와 `results.tsv`에 현재 자료와 각 실행의 종료코드가 남는다. 완료는 모든 계획 기록, 원문 재채점, 전달 토큰 대조, ZIP 검수로 확인한다. 실패 기록을 포함한 검수 완료와 정답률 개선은 각각 보고한다.

오프라인 요약의 `mean_offline_uncached_generation_seconds`는 제공 모델 전체 풀이와 수신 모델 생성 시간을 더한다. 제공 모델의 입력·출력 토큰도 함께 보고한다. 실제 요청 지연의 개선은 고정 제공 예산의 온라인 경로에서 같은 하드웨어 조건으로 별도 검증한다.

교수님 지시에 따른 부분 풀이 효과 분석에서는 전달문에 정답 결론이 들어간 사례를 수동 검토하고, 제외 사유와 동일 문항 기준선을 함께 기록한다. 자동 표면 일치 신호를 최종 의미 판정으로 쓰지 않는다. 전체 원기록과 진단 결과를 함께 보존한다. [11월 13일 회의](https://app.notion.com/p/11-13-URP-412f4466469e80fea2b6e5fc675a4f42)

개발 분할·seed 1개의 결과로 최종 성능을 확정하지 않는다. 평가 문항, 추가 seed, 정확도 허용 하락폭과 주 비교는 개발 결과를 검토해 최종 평가 전에 고정한다.
