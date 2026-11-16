# 출력 제약 v2와 A5000 재실행

기존 A5000 MMLU-Pro validation 2문항에서는 4B ON 두 건이 8,192토큰 한도에 도달했고, 8B가 맞는 선택지를 도출해도 답 태그를 빠뜨렸다. OFF 네 건도 서술형 풀이를 생성했다. 수학의 25% 목표 prefix에 있는 “So that would be H”를 이전 노출 휴리스틱이 놓친 사례도 확인했다.

## 변경한 실행 규약

주 비교는 `configs/pilot_qwen3_4b_8b_v2.json`(Qwen3-4B·Qwen3-8B)이다. 기존 혼합 세대의 `pilot_qwen35_v2.json`은 이전 실행을 재현하기 위해 보존한다. [선정 근거와 진행 중 작업을 기다리는 실행기](model-pair-selection.md)를 참조한다.

| 항목 | v2 |
|---|---|
| 제공 ON의 전체 새 생성 토큰 상한 | 32,768 (이전 8,192) |
| 수신/OFF 새 생성 토큰 상한 | 2,048 |
| 질문 지시 | `prompt_version=2`, 라벨/최종 답만 출력 명시 |
| 출력 정책 | `answer_policy=finite` |
| 기록/요약 스키마 | 3 |
| 다음 단계 준비 검사 | `solo_readiness.json`, `check-solo` |

샘플링 값·모델 revision·문항 선택 seed·생성 seed는 이전 v2 설정에서 유지했다. 모델 쌍만 같은 출시군으로 교체하고, 주 설정의 `model_pair_policy=same_family`가 계열·모델 클래스 혼합을 차단한다. 여러 변경을 적용한 복구 파일럿이므로 이전 실행과의 점수 차이를 특정 변경 하나의 효과로 해석하지 않는다.

최종 답변은 **토큰 생성 중에** 허용된 문법으로 제한한다. 선택지 문제는 질문에 표시된 라벨만 허용하고, AIME는 과제의 공개 정의인 정수 0~999를 허용한다. 범위를 구성할 때 정답·해설을 참조하지 않는다. 모델의 로짓에서 답을 선택하며 정답 라벨을 강제로 넣지 않는다. 태그·라벨만 강제하므로 틀린 선택지를 내면 그대로 오답이다.

OFF는 처음부터 `<answer>값</answer>`만 생성한다. ON은 생각 구간에서 자유롭게 생성하고 모델이 자연스럽게 닫는 토큰을 낸 뒤 같은 최종 답변 제약을 적용한다. solo ON/OFF·SELF·handoff·온라인 기준선/수신에 같은 최종 출력 정책을 적용한다. 닫는 답 태그가 완성되면 생성이 종료된다. 최종 답만을 내게 해도 모델 내부의 추론이 없었다는 증명은 아니다.

완성된 답을 사후에 골라내거나 설명 문장을 잘라 버리는 방식이 아니다. 생성 원문과 토큰 ID를 보존하고, 제약의 적용 구간과 허용 값의 정의를 `generation.answer_constraint`에 저장한다. ON 추론이 한도 안에 끝나지 않으면 닫는 생각 태그나 답을 만들어 넣지 않는다. 한도 확대도 완결·정답을 보장하지 않으므로 실제 GPU 파일럿에서 확인한다.

이 디코딩 제약은 실험 조건이다. 이전의 자유 생성 결과와 동일한 조건으로 합치거나, 자유 생성의 형식 준수율이 개선됐다고 표현하지 않는다. 지연 시간에는 생성 루프의 제약 처리 비용도 포함된다. 이 파일럿의 목적은 명시적 풀이 출력을 제한한 수신 조건을 구성하는 것이다.

v2 `finite`는 MMLU-Pro/LogiQA/ARC/ZebraLogic의 선택지 형식과 AIME에 적용한다. GSM8K 같은 자유 수치 답변과 OlympiadBench는 유한 답변 정책의 지원 대상이 아니며 실행 전 오류로 중단한다. 이 경우 정책을 몰래 해제해 계속 실행하지 않는다.

## 채점과 전달 준비

- `answer_format_valid`: 답 태그를 추출했는지.
- `answer_value_valid`: 실제 선택지 라벨/자료 형식에 맞는 값인지.
- `strict_answer_only`: 답 밖의 풀이·새 thinking 태그가 없는지.
- `output_contract_valid`: 위 최종 출력 조건과 길이 종료 조건을 만족하는지.

v2는 최종 출력 조건을 통과한 답만 정답으로 인정한다. 별도 raw 재검수가 이 진단과 답변 제약 메타데이터도 확인한다. v1은 당시 질문 지시와 채점 규칙으로 계속 검수할 수 있다. 기존 boxed 답을 새로 정답으로 인정하는 변경은 하지 않았다.

`check-solo`는 전체 문항×모델×seed의 ON/OFF 기록, 완결된 제공 추론, 모든 계획 cut, 실제 답 형식·기록 무결성을 검사한다. 실패하면 종료 코드 2다. v2의 `run --stage all`과 `run --stage handoff`도 이 검사에 실패하면 전달 모델 적재 전에 중단한다. `run --stage solo`는 실패 사례를 보존하고 보고서를 남긴다.

**정답률은 준비 통과 기준이 아니다.** 올바른 출력 형식으로 틀린 답을 낸 사례도 연구에 포함된다. 준비 실패를 이유로 문항을 삭제하거나 성공한 trace만 다시 뽑아 원래 표본을 대체하지 않는다.

## 노출 탐지와 수동 검토

새 탐지기는 `would be H`, `answer should be (H)`, `choose option H`, XML 답 태그, boxed 답과 선택지 언급을 찾는다. `cuts[*].exposure`와 전달 기록의 `exposure`에 탐지기 버전·후보 값·원문 위치·매치 문자열을 저장한다. `audit`는 저장한 근거를 다시 계산해 대조한다.

선택을 시사하는 표현은 `selection_candidate`, 단순 보기 언급은 `mention`이다. 어느 것도 의미상 정답 노출을 확정하는 판정이 아니다. 후보가 없으면 `status=unresolved`이고 `absence_proven=false`다. ‘탐지 못 함’을 ‘노출 없음’으로 바꾸지 않는다. 제공 모델이 생각 중 스스로 답을 말하는 현상도 보존한다.

`export-review`는 이제 전달 기록뿐 아니라 단독 생성과 제공 cut도 CSV로 내보낸다. 원문과 노출 근거를 읽고 `human_answer_exposure`, `human_trace_error` 등을 작성할 수 있다. 수동 판정 칸은 자동으로 채우지 않는다. 기존 검토 CSV는 덮어쓰지 않는다. 본 정답률은 전체 표본 기준을 유지하고 표면 노출을 제외한 값은 별도 진단으로만 사용한다.

## Backend.AI에서 실행

이전 실험이 끝난 checkout에서 먼저 최신 코드를 받는다.

```bash
cd /home/work/urp-trade-off/reasoning-handoff
git pull --ff-only
```

위 명령이 끝난 뒤 다음을 실행한다. 기존 `.venv-cu128`을 그대로 사용하므로 torch 재설치는 필요하지 않다.

```bash
(
  set -euo pipefail
  source .venv-cu128/bin/activate
  export HF_HOME=/home/work/urp-trade-off/hf-cache
  export PYTHONUNBUFFERED=1
  task_run="runs/mmlupro_qwen3_4b_8b_v2_$(date -u +%Y%m%dT%H%M%SZ)"
  mkdir -p runs
  nohup bash scripts/run_backendai_smoke_v2.sh "$task_run" \
    >"${task_run}.launch.log" 2>&1 < /dev/null &
  printf 'PID: %s\n실행 폴더: %s\n' "$!" "$task_run"
)
```

학교 VPN과 Chrome은 연결할 때 필요하다. `nohup`은 터미널 연결 종료에 대비하며, 학교 정책에 의한 세션 회수를 막는 기능은 아니다.

스크립트는 기존 `data/mmlupro_a5000_smoke2.jsonl`이 있으면 복사해 같은 두 문항을 사용한다. 없으면 같은 고정 revision·validation·seed 20261022로 두 문항을 준비한다. 별도 문항 파일은 두 번째 인수로 지정한다.

기본 스크립트는 preflight → solo → 요약 → 원문 검토 CSV → 준비 검사 순서로 실행한다. 세 번째 인수를 `all`로 지정하면 단독 준비를 통과한 뒤 전달/SELF까지 총 28건을 수행한다. 두 번째 인수 `-`는 같은 고정 seed로 MMLU-Pro validation 두 문항을 준비한다. 새 출력 폴더와 `run_config.json`, `inputs/`를 사용한다. 기존 폴더/동명 ZIP은 덮어쓰지 않는다. 명령 실패 때도 EXIT 처리로 ZIP을 저장하며 실패 종료 코드를 유지한다. SIGKILL·호스트 장애는 EXIT 처리를 실행하지 못할 수 있으므로 마운트된 폴더의 부분 기록도 보존한다.

파일 브라우저에서 `reasoning-handoff/runs/`의 새 실행 이름과 같은 `.zip`을 내려받는다. 정상 생성한 결과라면 `solo_readiness.json`, `summary.json`, `trace_review.csv`, `records/`, `logs/`를 확인할 수 있다. 준비 검사가 실패해도 ZIP과 원문을 검토하며 무조건 본 실험으로 넘어가지 않는다.

단독 준비 통과 후 같은 코드·환경·문항·설정으로 전달을 실행하는 명령:

```bash
python -m handoff.cli run --config runs/<새실행>/run_config.json \
  --data runs/<새실행>/inputs/items.jsonl --output runs/<새실행> --stage handoff
python -m handoff.cli audit runs/<새실행>
python -m handoff.cli summarize runs/<새실행>
```

`<새실행>`은 실제 생성된 폴더명으로 바꾼다. 기존 `mmlupro_a5000_smoke2` 폴더에 새 버전 생성을 이어 붙이지 않는다. 두 모델 동시 상주 온라인 실험의 메모리는 이번 순차 적재 파일럿과 별도로 검증해야 한다.
