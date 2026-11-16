기록 검수 — 전달이 실제로 적용됐는지 확인하기

새 실행은 다음 파일을 보존한다. 모두 `runs/` 아래 생성되며 Git에는 넣지 않는다.

| 파일 | 확인하는 내용 |
|---|---|
| `data_snapshot.json` | 실제 사용한 정규화 문항·정답. manifest의 문항 해시와 연결 |
| `logs/events.jsonl` | UTC 시각, PID, fingerprint, 단계 시작/완료/실패, 모델 로딩/준비, 요청 시작, 기록 저장 |
| `records/*.json` | 실제 프롬프트, 생성 토큰/원문, 제공 trace, 전달 prefix, 채점 |
| 전달 기록의 `source_record_key`, `source_record_digest` | 어떤 제공 기록에서 prefix를 가져왔는지와 그 기록의 해시 |
| `audit.json` | 원문 재채점·전달 대조·기록 누락/중복 검수 결과 |
| `solo_readiness.json` | v2 전달 전 단독 형식·추론 완결·cut 준비 검사 |
| 제공 cut/전달 기록의 `exposure` | 후보 값·표현·원문 위치·탐지 버전, 수동 검토 필요 여부 |
| `generation.answer_constraint` | v2 답변 제약 정책·허용 값의 정의·적용 구간 |

로그는 요청 단위로 남긴다. 토큰 단위 스트리밍이나 진행 중인 생성의 부분 토큰 저장은 하지 않는다. 실행 중에는 다음처럼 확인한다.

```bash
tail -f runs/<실행 이름>/logs/events.jsonl
```

`request_started` 뒤에 같은 key의 `case_saved`가 아직 없으면 해당 요청이 진행 중이거나 중단된 상태다. 예외로 종료되면 `stage_failed`가 남지만, 강제 종료(SIGKILL)·호스트 장애는 마지막 실패 이벤트를 남길 수 없다. 저장 완료한 문항은 원자적으로 교체된다. 로그·검수·스냅샷 파일 쓰기는 온라인 요청의 측정 구간 밖에서 수행한다. 프로세스나 tmux가 세션 종료 후 살아 있다고 가정하지 않는다.

단계가 정상 종료될 때 기록 무결성을 자동 검수한다. solo만 끝나 아직 handoff가 없는 것은 정상 중간 단계이므로 자동 검수는 누락만으로 실패하지 않는다. 기록 오류가 있으면 `run`이 실패하고 `audit.json`에 원인을 남긴다.

완료 후에는 엄격한 검수를 실행한다.

```bash
handoff audit runs/<실행 이름>
handoff summarize runs/<실행 이름>
```

합성 fixture의 summarize에는 기존대로 `--allow-synthetic`이 필요하다. audit 보고서의 `synthetic=true`와 모의 정답 수는 배관 검사이며 모델 성능이 아니다.

`audit`는 기록 오류가 있거나 예정 기록이 누락되면 보고서를 저장하고 종료 코드 2로 실패한다. 진행 중 스캔은 `--allow-incomplete`로 누락만 허용할 수 있다. 이 옵션도 원문 채점 불일치나 잘못된 prefix를 허용하지 않는다. 실행 중 파일 집합은 바뀔 수 있으므로 최종 판정은 실행 종료 후 다시 한다.

```bash
handoff audit runs/<실행 이름> --allow-incomplete
# 기본 보고서 대신 별도 파일에 보존할 수도 있다.
handoff audit runs/<실행 이름> --output runs/<실행 이름>/audit-final.json
```

검수는 다음을 대조한다.

- 문항 스냅샷과 manifest의 해시, 문항 ID, 계획의 조건/key.
- 누락, 중복, 계획에 없는 기록, 다른 fingerprint 또는 synthetic 여부의 혼입.
- 저장한 출력 토큰 수와 ID 수. 모의 실행에서는 실제 UTF-8 디코딩 결과도 대조.
- ON은 유효하게 닫힌 trace 뒤의 답, OFF는 실제 생성 원문의 답을 추출해 원본 정답으로 재채점. 닫히지 않은 ON trace 안의 답을 정답으로 세지 않음.
- 실제 출력에 답이 없는데 `evaluation.answer`, `correct`, `answer_format_valid`가 성공으로 기록된 경우.
- 오프라인은 제공 기록의 키/해시, 저장된 cut, 제공 trace의 앞부분 토큰과 전달 prefix의 일치.
- 온라인은 해당 요청의 제공 생성 원문과 prefix의 일치, 제공 질문과 토큰 길이.
- 수신 프롬프트가 같은 prefix를 닫힌 추론 구간에 실제로 주입했는지.

새 `record_schema_version=2` 실행의 summarize도 위 검수를 먼저 통과해야 표를 생성한다. 실패하면 기존 기록을 수정하거나 잘못된 표를 새로 생성하지 않고 오류를 반환한다. 이미 있던 summary는 자동 삭제하지 않으므로, 실패 후 그 파일을 최신 결과로 사용하지 않는다.

`integrity_ok`는 위 기록 대조 성공, `complete`는 현재 plan에 있는 기록의 존재 여부다. 둘 다 true여도 정답률이 높거나 모든 생성이 유효하다는 뜻은 아니다. `counts.invalid_source_records`, `counts.records_without_answer`, `counts.correct_from_raw`와 summary의 형식/길이 실패를 함께 본다. online plan에 한 방향만 등록했다면 반대 방향의 미실행은 알 수 없으므로 두 방향 명령을 모두 수행해야 한다.

원문을 해석해 추론의 논리적 타당성을 판정하거나 실제 모델 토큰 ID를 토크나이저로 재디코딩하는 검사는 하지 않는다. 서로 일관되게 조작된 파일을 외부 서명 없이 진품이라고 증명할 수도 없다. 따라서 자동 검수 통과 후에도 `handoff export-review runs/<실행 이름>`으로 원문을 검토한다. 기존 수동 검토표는 덮어쓰지 않는다.

export-review는 단독 생성과 제공 cut도 포함한다. 새 노출 탐지기의 `unresolved`/`absence_proven=false`는 의미상 노출이 없다는 판정이 아니다. 단순 보기 언급과 답 선택 후보의 근거를 구분하며 수동 판정 칸은 비워 둔다. 스키마 3의 audit는 새 답변 계약과 노출 근거도 재계산한다. v1 프롬프트·채점은 당시 규약으로 검수한다. 자세한 정책과 실패 후 재실행은 [v2 안내](smoke-v2.md)를 따른다.

`strict_answer_only_rate`는 생성이 완료된 기록을 분모로 하고 그 수는 `strict_answer_only_n`이다. 무효 제공 trace는 생성 준수율의 분모에 넣지 않지만 전체 정확도에서는 시스템 실패로 계속 포함한다. `synthetic`은 JSON 불리언이어야 하며 숫자 0/1로 대체할 수 없다.

`trace_complete_count`는 `solo_on`과 `online_solo_on`의 실제 생성 원문에서 유효하게 닫힌 추론을 센다. 분모 `trace_completion_n`은 해당 그룹의 저장 완료된 ON 생성 수다. 온라인은 별도의 `trace` 객체를 저장하지 않으므로 과거 요약의 online 값 0은 실제 미완결과 구별해야 한다. 예산에 맞춰 중간에서 자르는 online donor의 `donor_trace_status`는 이 수신 ON 완결 집계와 별개다. 요약 재생성만으로 보완할 수 있으며 GPU 재생성은 필요하지 않다. 원본 요약은 보존하고 분석용 복사본에서 재생성한다.

`repetition_detected`는 하나의 생성 원문 안에서 20·30·50·75·100문자짜리 동일 문자열이 비중복으로 3회 이상 나타나는지 보는 검토 신호다. 반복 구간 사이에 다른 풀이가 있어도 탐지하며, 최종 답변 중복이나 무한 루프를 확정하지 않는다. `max_repeated_span`은 가장 긴 반복 구간이 아니라 긴 후보 길이부터 찾다가 선택한 한 문자열이고, `repetition_start_char`는 그 문자열의 두 번째 출현 위치다. `repetition_ratio`는 선택한 문자열 길이×출현 횟수/전체 생성 문자 수로서 전체 의미상 반복량을 나타내지 않는다. 원문의 문맥·총 토큰 수·완결 여부를 함께 검토하고 이 플래그만으로 기록을 삭제하거나 샘플링을 바꾸지 않는다.

업데이트 전 결과를 보존하는 방법:

- 기존 GPU 프로세스가 돌고 있는 checkout에서 코드를 갱신하지 않는다. 기존 실행이 끝나거나 안전하게 중단된 뒤 새 커밋·새 출력 폴더로 진행한다.
- 코드 변경으로 fingerprint가 바뀌므로 구버전 실행 폴더에 새 코드를 이어 붙이지 않는다.
- 구버전 실행에 문항 스냅샷이 없으면 `handoff audit runs/<이전 실행> --data <원본.jsonl>`로 원본 문항을 제공한다. 제공 기록 해시가 없는 구형 기록은 경고가 남는다.
- 구버전 summarize는 호환용으로 남으며 `record_audit`가 미검증임을 표시한다. 연구에 사용하기 전에 원본 자료로 audit하고 버전 차이를 확인한다.
- summary v2는 전체 문항의 `accuracy`가 주지표이고, 표면 일치 제외 결과는 별도 진단 필드다. 이전 요약의 같은 이름과 의미가 다르다. 재집계할 때는 버전·정책·분모를 함께 보존한다.
