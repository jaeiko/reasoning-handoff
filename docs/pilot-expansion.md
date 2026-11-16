# Backend.AI: 두 문항 확인 뒤 MMLU-Pro 10문항으로 확대하기

같은 출시군 Qwen3-4B·Qwen3-8B의 두 문항 offline 파일럿에서 단독/전달/SELF 28개 기록이 저장되고 원문·prefix 대조를 통과했다. 이 단계는 실행 경로 확인이며 본실험의 성능 비교를 대신하지 않는다. 다음 파일럿은 문항 수만 늘린다.

## 고정하는 조건

- 모델·revision, BF16, 생성 seed 17, ON/OFF 샘플링, 생성 상한, 답변 제약 정책, 전달 비율은 기존 `configs/pilot_qwen3_4b_8b_v2.json`을 유지한다.
- MMLU-Pro의 고정 revision validation 분할과 문항 선정 seed 20261022를 유지한다. 동일한 선정 순서에서 처음 10개를 사용하므로 기존 두 문항이 포함되고 8개가 추가된다. test 분할은 이 개발용 파일럿에 사용하지 않는다.
- 두 모델을 순차 적재하는 offline 비교다. 동시 상주 online 비교는 별도 자원 검증이 필요하다.
- 반복·정답 결론 노출은 검토 신호로 보존한다. 플래그만으로 오답을 제외하거나 반복 패널티를 사후 변경하지 않는다.

## 실행

현재 실행이 끝난 뒤 Backend.AI 웹 터미널에서 수행한다. 우선 인증이 필요한 fetch를 완료한다.

```bash
cd /home/work/urp-trade-off/reasoning-handoff
git fetch origin main
```

다음 블록은 fetch한 커밋의 별도 worktree에서 실행하며 기존 checkout과 결과를 보존한다. 가상환경·모델 캐시는 재사용하고 패키지를 재설치하지 않는다.

```bash
(
set -euo pipefail
export HANDOFF_VENV="$PWD/.venv-cu128"
export HF_HOME=/home/work/urp-trade-off/hf-cache
task_revision="$(git rev-parse origin/main)"
git show "${task_revision}:scripts/launch_qwen3_pilot.sh" > /tmp/launch-qwen3-pilot10.sh
bash /tmp/launch-qwen3-pilot10.sh "" "$task_revision" 10
)
```

세 번째 인수 `10`이 문항 수다. 생략하면 기존 두 문항 동작을 유지한다. `20`도 같은 방식으로 지정할 수 있지만 이번 단계는 10문항으로 정의한다. 첫 번째 빈 인수는 대기할 기존 실행이 없다는 뜻이다. 진행 중인 이전 handoff 실험을 기다려야 하면 해당 실행기의 PID를 넣는다. 동일 저장소의 제어 파일럿 잠금으로 중복 예약을 막는다.

10문항에서는 옛 두 문항 파일을 재사용하지 않는다. 새 실행 폴더 안에 문항과 metadata를 준비하고 문항 수를 검사한 다음 모델을 적재한다. 문항 수가 다르면 GPU 실행 전에 중단하고 증거 ZIP을 남긴다. 실제 데이터 다운로드와 GPU 생성은 사용자의 Backend.AI 세션에서 이 명령을 실행할 때 수행된다.

## 예정 기록 수와 확인할 내용

| 단계 | 기록 수 |
|---|---:|
| 4B·8B 각각 풀이 ON/OFF | 40 |
| 4B→8B·8B→4B 각각 25/50/75/100% 전달 | 80 |
| 각 모델의 자기 풀이 50% 재입력(SELF) | 20 |
| 합계 | 140 |

단독 완결·형식 검사를 통과해야 전달을 수행한다. 실패하면 실패 원문·로그를 보존하고 전달을 중단한다. 따라서 ZIP이 만들어졌다는 사실만으로 140건 성공을 판정하지 않는다. 원래 두 문항의 28건은 새 실행에 이어 붙이지 않는다.

`logs/prepare.log`와 `logs/input-count.log`에서 10문항을 확인하고, `manifest.json`·`data_snapshot.json`에서 실제 ID/분할/seed를 확인한다. `request_started`는 요청 시작, `case_saved`는 개별 저장, `stage_completed`와 `run_status.json` exit_code=0은 실행 종료 증거다.

조건별 정답 수, 출력 길이·완결 여부, 반복된 원문의 문맥, 정답 결론이 prefix에 이미 적혔는지, 잘못된 추론을 받은 뒤 답이 어떻게 달라졌는지를 함께 본다. 10문항·seed 1개는 확장 파일럿이고 최종 본실험이 아니다. 반응이 좋아 보인 비율만 결과를 본 뒤 주 조건으로 바꾸지 않는다.

오프라인은 전체 제공 trace를 먼저 생성한 뒤 절단하므로 25% 전달을 75%의 계산 시간 절약으로 해석하지 않는다. 반복을 포함한 실제 생성 비용도 기록하고, 이번 단계는 전달 품질·실패·노출을 확인하는 데 사용한다. 반복 처리와 온라인 비용 비교의 범위는 [프로토콜의 해석 규칙](protocol.md#8-반복-신호의-취급과-파일럿의-해석-범위)을 따른다.

## Validation 70문항 전체

같은 명령의 문항 수를 `70`으로 지정한다. 고정 validation 70문항을 모두 새로 준비하고 `N/A` 자리표시자가 빠진 입력으로 기존 10문항도 다시 측정한다. 단독 ON/OFF 280건, 양방향 전달 560건, SELF 140건으로 총 980건을 계획한다. `Results:` 경로에는 `_pilot70_`이 들어간다. 별도 평가에 사용할 test 분할은 그대로 둔다.

## 자동 진행 확인

제어 실행기의 `Watch:` 뒤 명령을 별도 터미널에서 실행한다. 아래 명령의 `RUN`은 실행기가 출력한 `Results:` 전체 경로다. `checkout`은 실행기의 `Code:` 전체 경로이고 `HANDOFF_VENV`에는 해당 장비의 Python 환경 경로를 사용한다.

```bash
PYTHONPATH="$checkout/src" "$HANDOFF_VENV/bin/python" -m handoff.progress watch "$RUN"
```

기본 10초마다 실행 단계와 조건별 계획 대비 저장 수, 마지막 요청·저장 시각을 표시한다. `--interval 5`로 간격을 바꾸고 `--once`로 한 번만 확인한다. 진행 상태는 `$RUN.progress.txt`와 `$RUN.progress.json`에 갱신된다. 두 파일은 실행 결과와 같은 상위 폴더에 저장되므로 실행 시작 전에 감시를 켤 수 있다. Ctrl+C는 별도 감시 프로세스만 종료한다.

- `running`은 Linux에서 동일한 실행기 프로세스의 생존을 확인했다는 뜻이다. `waiting_for_launch`는 시작 기록을 기다리는 상태다.
- `completed`는 종료코드 0, 감사 통과, 계획의 기록 파일 전부, 발행된 ZIP의 CRC와 증거 파일의 일치를 확인했을 때 표시된다.
- `failed`는 비정상 종료나 새 실행기의 ZIP 실패 상태다. `incomplete`는 감사 또는 계획 충족 조건을 확인하지 못한 상태다. `solo`만 수행한 실행은 전체 계획의 일부만 생성한다.
- `exit_unrecorded`는 최종 상태를 확인할 수 없다는 뜻이다. 예전 실행은 `run_status.json`과 검증된 ZIP으로 완료를 확인할 수 있다. 실행기가 중단되어 최종 상태를 남기지 못하면 로그의 마지막 이벤트를 함께 표시한다.

같은 제어 실행기로 [온라인 MMLU-Pro 파일럿](online-pilot.md)을 실행할 수 있다.

## 결과 파일

결과는 기존 원본 저장소의 아래 위치에 저장된다. `<UTC>` 부분은 실제 실행 시각이다.

```text
/home/work/urp-trade-off/reasoning-handoff/runs/mmlupro_qwen3_4b_8b_v2_pilot10_<UTC>.zip
/home/work/urp-trade-off/reasoning-handoff/runs/mmlupro_qwen3_4b_8b_v2_pilot10_<UTC>.launch.log
```

파일 브라우저에서는 `urp-trade-off → reasoning-handoff → runs`로 이동한다. 위 두 파일을 보내면 설정·문항·원문·전달 대조·채점·반복을 함께 검토할 수 있다. 진행 중 ZIP이 없으면 `.launch.log`와 해당 실행 폴더의 `logs/events.jsonl`을 먼저 확인한다. 실제 결과 파일·가상환경·캐시는 Git ignore 대상이다.
