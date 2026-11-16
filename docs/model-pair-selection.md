# Qwen3 4B·8B 통제 비교와 안전한 재실행

2026-11-16 확인. 크기는 모델의 파라미터 수를 뜻한다. 주 비교는 같은 계열·출시군 안의 크기별 모델 간 전달로 정의한다. 크기별 모델은 세부 구조와 학습 결과도 달라 순수한 파라미터 수만의 인과 효과를 완전히 분리했다고 쓰지 않는다.

## 선택한 공식 모델

| 역할 | 모델 | 고정 revision |
|---|---|---|
| S | Qwen/Qwen3-4B | `1cfa9a7208912126459214e8b04321603b3df60c` |
| L | Qwen/Qwen3-8B | `b968826d9c46dd6066d109eabc6255188de91218` |

[공식 Qwen3 문서](https://github.com/QwenLM/Qwen3)는 원본 출시군(Qwen3-2504)의 4B·8B와 thinking ON/OFF 전환을 명시한다. Qwen3-2507은 4B와 더 큰 30B-A3B/235B-A22B를 공개하며, Instruct와 Thinking의 모드를 분리한다. 4B 변형만 2507로 바꾸고 8B는 원본을 쓰면 다시 출시 버전이 섞인다.

[공식 Qwen3.5 문서](https://github.com/QwenLM/Qwen3.5)의 확인된 소형 모델 목록은 0.8B/2B/4B/9B다. 정확히 4B·8B라는 조건의 같은 출시군 짝이 아니다. Qwen3.6/3.8의 공개 목록에서도 해당 크기 쌍을 확인하지 못했다. 모든 회사 모델에 대한 최신성 순위를 주장하지 않으며, 이 프로젝트의 Qwen·정확한 4B/8B·ON/OFF 조건을 만족하는 검증된 조합을 채택한다.

`configs/pilot_qwen3_4b_8b_v2.json`은 이전 v2에서 모델·장치 키만 교체하고 같은 계열 검사 정책을 추가한다. 문항, seed 17, BF16, ON/OFF별 샘플링, 제공 32,768/수신 2,048토큰, 유한 답변 디코딩은 유지한다. `model_pair_policy=same_family`는 등록된 모델의 계열·클래스가 같은지 검사한다. 학습 자료/최적화 과정이 완전히 같다는 자동 인증은 아니다.

기존 `pilot_qwen3.json`은 1.7B·4B의 v1 호환 설정이다. 새 4B·8B 설정을 대신하지 않는다. Qwen3.5·Qwen3 혼합 설정도 이전 기록의 재현과 별도 교차 세대 실험을 위해 보존한다.

## 동시 푸시 검토

`sky-1710`의 `a691464`와 병합 `e826689`를 fetch하여 최신 main에 fast-forward한 뒤 검토했다. 5개 파일의 26줄 추가/9줄 삭제 변경이다.

- `partial_invalid` 상태 구분, 반복 검사 마지막 후보 포함, UTF-8 코드 해시, 누락 trace 메시지, 온라인 trace 초기화는 유지한다.
- 한 문항의 bootstrap `ci95=null`은 유지한다. 단 한 문항으로 재표집 신뢰구간을 주장하지 않는다.
- 완료한 생성만의 `strict_answer_only_rate`는 유지하고 실제 분모 `strict_answer_only_n`을 추가한다. 전체 정확도에서는 무효 소스 실패를 계속 포함한다.
- `synthetic` 비교를 `is not`에서 `!=`로 바꾼 부분은 추가 보완했다. JSON의 정수 0을 false 대신 넣었을 때 당시 audit가 통과하는 것을 제출된 실험의 임시 복사본에서 재현했다. 양쪽 값의 bool 타입을 명시적으로 검사한 뒤 비교하며, 정수 1을 true로 허용하는 경우도 회귀 검사한다.

서하의 병합을 기반으로 새 커밋을 쌓는다. 기존 커밋/결과/작성자 이력을 다시 쓰지 않는다. 일반 GPU 경로만 수정하고 Colab 브랜치는 변경하지 않는다.

## 진행 중 작업을 보존하며 새 파일럿 예약하기

아래는 **Backend.AI Linux 웹 터미널**에서 수행한다. 먼저 fetch만 하므로 현재 실행 중인 checkout의 소스는 바뀌지 않는다. 인증이 필요하면 이 명령에서 완료한다.

```bash
cd /home/work/urp-trade-off/reasoning-handoff
git fetch origin main
```

이 명령이 완료되면 다음을 실행한다. 1446은 앞서 실행한 `run_backendai_smoke_v2.sh`의 PID다. 이 작업이 이미 종료됐다면 바로 새 실행으로 진행한다. 다른 PID로 바뀌었다면 해당 실험 스크립트의 PID를 사용한다.

```bash
task_revision="$(git rev-parse origin/main)"
git show "$task_revision:scripts/launch_qwen3_pilot.sh" > /tmp/launch-qwen3-pilot.sh
bash /tmp/launch-qwen3-pilot.sh 1446 "$task_revision"
```

실행기는 다음을 수행한다.

1. 가져온 커밋의 별도 Git worktree를 스토리지에 만든다. 현재 작업 폴더의 HEAD/파일은 유지한다.
2. 기존 CUDA 환경과 HF 캐시를 재사용한다. `HANDOFF_VENV`, 활성 venv/Conda urp, 프로필별 저장소 환경에서 호환되는 후보를 고른다. 감지는 선택한 커밋의 스크립트로 수행한다. 새 worktree의 `src`를 PYTHONPATH의 맨 앞에 넣어 이전 editable 설치 경로가 새 코드보다 우선하지 않게 한다. 패키지를 재설치하지 않는다.
3. 지정한 PID가 본인 소유의 handoff 실행인지 확인하고 종료를 기다린다. 프로세스를 종료시키는 신호는 보내지 않는다. PID가 다른 작업으로 재사용됐다면 시작하지 않고 오류를 남긴다. 대기 프로세스는 GPU 모델을 적재하지 않는다.
4. 같은 원본 저장소에서 제어 파일럿이 중복 예약되지 않도록 잠근다. 예약한 셸은 nohup으로 실행된다.
5. 기존 MMLU-Pro 두 문항을 복사하고 새 설정의 단독 8건을 실행한다. 준비 검사를 통과하면 4B→8B/8B→4B 전달 16건과 SELF 4건까지 **총 28건**을 수행한다. 준비 실패 시 해당 기록을 보존하고 전달을 중단한다.
6. 원래 저장소의 `runs/mmlupro_qwen3_4b_8b_v2_<UTC>/`와 같은 이름의 ZIP에 결과를 저장한다. 이전 결과는 덮어쓰지 않는다.

출력된 PID는 예약된 실행기의 PID다. 실제 GPU 계산 여부는 새 `.launch.log`의 `request_started`와 `nvidia-smi`로 확인한다. 대기 중에는 `.launch.log`와 `logs/wait.log`에 상태가 남는다. PID 대기는 학교의 세션 회수 정책을 막지 않는다.

새 worktree 폴더와 run_config/commit을 실험 기록으로 보존한다. 새 실험 중에는 해당 worktree의 소스도 갱신하지 않는다. A5000에서 Qwen3-4B를 처음 쓰면 약 4B 모델의 가중치를 추가 다운로드할 수 있다. 8B 캐시는 재사용한다. 실제 GPU 완결률·정확도·시간은 새 결과로 확인해야 한다.

두 문항 결과를 확인한 뒤에는 [10문항 확대 안내](pilot-expansion.md)를 따른다. 실행기의 세 번째 인수로 `10`을 지정하며, 기존 두 문항 파일을 다시 쓰는 대신 동일 validation 분할·선정 seed의 처음 10문항을 새 실행에 준비한다. 모델·생성 조건은 유지하고 결과 이름은 `mmlupro_qwen3_4b_8b_v2_pilot10_<UTC>`로 구분한다.
