# AIME 2025 입력 표기 복원 v2

새 입력은 `math-ai/aime25`의 고정 revision `563bb8404243c5f09de6ec262f2db674fe5bce9b`에서 **내부 ID18번의 분수5곳·27번의 분수1곳·19번의 삼각형1곳**만 수정한다. U+000C + `rac`을 `\frac`으로, 탭 + `riangle`을 `\triangle`으로 복원한다. 문항 ID·정답·문항 순서·나머지27문항은 바꾸지 않는다. 모델이 틀린 계산을 수정하거나 정답을 입력에 넣는 조치가 아니다.

두 문항만 복원한 로컬 검토본v1은 GPU에서 사용하지 않았다. 전체 제어 문자 검토에서19번이 추가로 확인돼, 실제 실행에는 세 문항을 복원한v2를 사용한다. 중간 검토본과 기존 실험 기록은 보존한다.

## 원문 대조와 범위

- 내부18번은 [2025 AIME II 4번](https://live.poshenloh.com/past-contests/aime/2025II/problem/4)이다. 곱에 나타나는 분수 표시를 대조했다.
- 내부19번은 [2025 AIME II 5번](https://live.poshenloh.com/past-contests/aime/2025II/problem/5)이다. DEF의 외접원을 설명하는 삼각형 표시를 대조했다.
- 내부27번은 [2025 AIME II 13번](https://live.poshenloh.com/past-contests/aime/2025II/problem/13)이다. 기약분수 m/n 표시를 대조했다.
- 비교한 페이지는 MAA의 사용 허가를 받은 LIVE by Po-Shen Loh의 문제·자체 해설이다. MAA 공식 해설이라고 표현하지 않는다.
- [데이터셋 원본](https://huggingface.co/datasets/math-ai/aime25/blob/563bb8404243c5f09de6ec262f2db674fe5bce9b/test.jsonl)은 그대로 보존한다. upstream 자체를 수정한 것은 아니다.
- 예상한 revision·문항 ID·수정 전후 문장 해시·교체 횟수가 모두 맞을 때만 복원한다. 알 수 없는 제어 문자나 바뀐 문장은 임의로 고치지 않는다.
- 표준 입력 검사는 줄바꿈·탭·CR 이외의 ASCII 제어 문자와 DEL을 거부한다. 정상 LaTeX의 역슬래시는 유지한다. 잘못된 문항은 준비 파일을 쓰기 전에 거부한다.
- 고정 AIME 원문에는 들여쓰기용 탭이 없다. 알려진19번을 복원한 뒤에도 원문에 탭이 남으면, LaTeX 손상 가능성을 검토하도록 거부한다. 일반 문서의 정상 탭을 일괄 삭제하지 않는다.

## 새 입력과 출처 기록

일반 `handoff.cli prepare --dataset aime2025`는 복원v2를 적용한다. 기존 고정 입력은 아래 도구로 **새 파일**을 만든다. 이미 존재하는 입력이나 메타데이터는 덮어쓰지 않는다.

```bash
python -m handoff.aime25_inputs \
  --source OLD_RUN/inputs/aime2025.jsonl \
  --output NEW_INPUTS/aime2025.jsonl
```

원본 파일·메타데이터의 SHA-256, 수정 전후 문항 해시, 교체 횟수와 입력 버전을 새 메타데이터에 남긴다. 모델의 정답·해설은 복원 함수가 읽지 않는다. 기존 고정30문항의 내용 해시는 `6ac2c533e1ef12eb7d195db63c86b82a3196ebcdb0c20a575250eb8d21aac85e`, 수정 후에는 `68978d233ccc8f915016a98bb22ffab744b4c80a9593e417a7d3380fc420743a`다. 이 값은 `core.digest`의 canonical JSON 해시이며 파일 바이트 SHA-256과 구분한다.

## 무엇을 다시 실행하나?

**새 AIME30문항 전체를 같은 코드·입력·설정으로 다시 비교한다.** 수정한 문항의 좋은 결과만 기존 결과에 끼워 넣지 않는다. 입력을 바꾸지 않은 MMLU-Pro·ZebraLogic을 이번 표기 수정 때문에 다시 실행할 필요는 없다. 서로 다른 코드 버전의 결과는 구분해 기록한다.

```bash
python -m handoff.controlled prepare --inputs NEW_INPUTS \
  --config configs/controlled_qwen3_v4.json --datasets aime2025 \
  --output NEW_RUN --session SESSION_NAME
python -m handoff.controlled supervise NEW_RUN
```

- 각 문항은 4B·8B가 혼자 끝까지 푸는 기준선을 먼저 새로 만든다. 그 뒤 추가 풀이0/128/512, 다른 모델의 풀이25/50/75/100%, 예측 답만 전달, 자기 풀이 재사용을 실행한다. 오프라인은 문항당32조건이다.
- 같은 반복에서 실제 온라인 조기 중단과 예산을 맞춘 단독 풀이28조건을 비교한다.
- 반복17·29·43을 유지한다. 오프라인2,880+온라인2,520=5,400조건이다. 기존 v4의 모델·정밀도·답 선택 설정·토큰 한도를 바꾸지 않는다.
- 변경 전 결과·오답·토큰 한도 실패는 그대로 남긴다. 실패를 성공할 때까지 자동 재시도하지 않는다. 입력 수정이 모델의 수학 오류나 한도 도달을 해결했다고 가정하지 않는다.

## 실행 중인 작업 보호와 실제 적용 확인

main 반영과 GPU 실행 코드 교체는 서로 다르다. 기존 작업은 고정 worktree와 입력 사본을 유지한다. 그 경로에서 `git pull`하거나 입력 파일을 고치거나 기존 프로세스를 종료하지 않는다.

새 작업은 새 commit의 깨끗한 worktree·새 입력·새 실행 폴더를 사용한다. 공용 GPU 잠금이 반환될 때까지 기다린 뒤 다른 GPU 프로세스가 없는지 확인하고 시작한다. 다른 작업을 종료해 자리를 만들지 않는다. 대기 중에는 새 모델을 적재하지 않는다.

시작 전에는 실제 import 경로·commit·코드 해시·입력 해시·복원 버전·5,400조건 계획을 대조한다. 시작 후에는 `execution.json`의 commit·코드 해시와 실제 저장 프롬프트의 `\frac`을 다시 확인한다. **대기 등록만 확인한 상태를 새 GPU 실험 시작·성공으로 보고하지 않는다.**
