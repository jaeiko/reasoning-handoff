# 고정 시점에서 풀이를 받아 이어 풀기

AIME 2025와 MMLU-Pro에서 제공 모델의 풀이 앞부분을 받은 수신 모델이 남은 추론을 직접 생성한다. 4B→8B와 8B→4B를 모두 실행한다. PR #15에서 공유하는 Qwen 프롬프트·생성·채점 코드를 사용한다. 이 실험에서는 토큰 수와 완성 풀이의 비율로 전달 시점을 정한다. 판정기가 핵심 단서를 선택하는 실험에는 별도의 실행 문서를 사용한다. [PR #15](https://github.com/jaeiko/reasoning-handoff/pull/15)

| 데이터셋 | 고정 입력 | 온라인 토큰 상한 | 오프라인 구간 |
|---|---|---|---|
| AIME 2025 | test 전체 30문항 | 8,192 · 16,384 · 36,864 | 25 · 50 · 75 · 100% |
| MMLU-Pro | validation 전체 70문항 · 14개 분야 | 256 · 512 · 1,024 | 25 · 50 · 75 · 100% |

## 시작하기

아래 명령을 리눅스 연구실 GPU에서 실행한다. 준비 명령이 허깅페이스의 고정 버전에서 자료를 받고 학교 서버에 저장한 문항 파일의 SHA-256과 대조한다. 문항과 보기 순서, 정답까지 일치해야 통과한다. 처음에는 데이터와 모델을 내려받을 네트워크 연결이나 해당 버전이 있는 로컬 캐시가 필요하다.

```sh
git clone --branch experiment/fixed-cut-receiver-continuation --single-branch https://github.com/jaeiko/reasoning-handoff.git
cd reasoning-handoff
python -m venv .venv
. .venv/bin/activate
python -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -e '.[gpu-cu128]'
python scripts/run_fixed_cut_continuation.py prepare runs/lab-fixed-seed17
python scripts/run_fixed_cut_continuation.py canary runs/lab-fixed-seed17
python scripts/run_fixed_cut_continuation.py run runs/lab-fixed-seed17
```

- `prepare`는 GPU 없이 가능하다. 학교의 문항 정렬 시드는 **20261022**, 모델의 생성 시드는 **17**이다. AIME 세 문항(18·19·27)의 깨진 수식 표기를 학교 실행과 같은 방식으로 복원하고, MMLU-Pro에서는 빈 보기 `N/A`를 빼면서 보기 글자와 정답 글자를 함께 옮긴다. 허깅페이스에 표시되는 문제 번호와 결과 파일의 문항 ID를 함께 기록한다. [AIME 고정 버전](https://huggingface.co/datasets/math-ai/aime25/tree/563bb8404243c5f09de6ec262f2db674fe5bce9b) · [MMLU-Pro 고정 버전](https://huggingface.co/datasets/TIGER-Lab/MMLU-Pro/tree/b189ec765aa7ed75c8acfea42df31fdae71f97be)
- 학교와 같은 CUDA 12.8, BF16 환경을 기준으로 했다. 기본은 첫 번째 GPU에 4B, 두 번째에 8B를 올린다. 한 장만 쓸 때는 두 모델의 가중치와 긴 문맥이 함께 들어가는 GPU에서 `canary`와 `run` 끝에 `--one-gpu`를 붙인다. 모델 버전은 코드에서 고정한다.
- `canary`는 각 데이터셋의 첫 문항에서 양방향·일곱 지점을 검증한다. 최대 28회다. `canary-report/paired-results.csv`에서 실제 전달 여부, 수신 모델의 답, 단독 완주를 확인한다. 같은 폴더에 `run`하면 완료된 기록을 재사용한다. 본실험의 이어 풀기는 온라인 최대 600회, 오프라인 최대 800회다.
- **같은 전달문에서 즉답과 이어 풀기까지 비교**하려면 `run` 명령 끝에 `--compare-off`를 붙인다. 같은 시드·문항·제공 원문에서 즉답 A와 B를 각각 최대 1,400회 추가한다. 학교 예약과 중복되는 계산을 줄이기 위해 기본 실행은 이어 풀기와 단독 대조군을 측정한다. 연구실 GPU의 실제 속도는 같은 장비에서 측정한 대조군과 비교한다.

## 어떤 문장을 받나

| 조건 | 제공 풀이 다음에 들어가는 내용 | 수신 모델이 하는 일 |
|---|---|---|
| 이어 풀기(기본) | 열린 `<think>` 안에 제공 풀이를 넣고 그 끝에서 생성을 시작 | 자체 추론을 더 쓰고 닫은 뒤 답함 |
| 즉답 A(선택) | 제공 풀이 다음에 `</think>` | 답 형식에 맞춰 바로 답함 |
| 즉답 B(선택) | 아래 전환 문장을 한 번 넣고 `</think>` | 답 형식에 맞춰 바로 답함 |

교수님이 제안한 전환 문장의 원문은 `Considering the limited time by the user, I have to give the solution based on the thinking directly now.`이다. 받는 모델의 단독 완주와 보낸 모델의 단독 완주는 모두 추론을 켠 상태에서 측정한다. 같은 문항의 두 모델 무힌트 즉답과 온라인의 수신 모델 단독 동일 토큰 상한 결과도 기록한다.

## 결과 확인

- `report/paired-results.csv`에서 한 행은 한 문항·시드·방향·전달 지점이다. `delivered`는 수신 모델이 전달문을 넣은 요청을 실제 수행했는지, `correct`는 해당 실행의 정오를 뜻한다. `solo_full_correct`는 수신 모델 단독 완주, `provider_solo_full_correct`는 제공 모델 단독 완주다. 선택 조건까지 실행한 표는 `report-off-on/`에 있다.
- `seconds`와 `tokens`는 실제 전달 지점까지 제공 모델이 쓴 양에 수신 모델 비용을 더한다. 오프라인에서는 원본을 끝까지 생성하며 각 토큰의 실제 도달 시각을 기록하고, 정해진 비율 이내의 문장 경계를 고른다. `physical_full_seconds`와 `physical_full_tokens`는 제공 모델 완주를 포함한 비용이다. 총 토큰은 두 모델의 입력과 출력을 모두 포함한다. 오프라인 제공 모델과 그 단독 완주는 토큰마다 GPU 동기화를 하는 동일한 실행을 공유한다. 다른 장비에서 잰 절대 시간에는 장비 차이도 반영된다.
- `results/*.json.gz`의 `receiver_raw.stages[].prompt`가 수신 모델이 실제 받은 전체 입력이다. `prefix_text`에는 준비한 풀이가 남고, `delivered=true`일 때 실제로 그 풀이를 보냈다. `source_ref`와 같은 `record_digest`를 가진 `sources/*.json.gz`에서 제공 모델의 전체 입력과 생성 결과를 볼 수 있다. `controls/*.json.gz`에는 단독 조건의 원본이 저장된다.
- 전달 가능한 풀이가 생기지 않았거나 수신 모델이 입력을 받지 못하면 미전달로 기록한다. 요약은 전체 시도와 실제로 보낸 경우를 구분한다. 고정 토큰·비율에서는 정답이 이미 등장할 수 있으므로 채점 후 표시한 노출 후보와 전달문을 함께 확인한다. 이 정보는 중단 시점이나 모델 입력을 만드는 데 쓰지 않는다.

- `status.json`에는 각 데이터셋·방향·전달 지점·수신 조건별로 시도한 횟수, 실제로 전달한 횟수, 채점 가능한 응답 수가 남는다. 모든 시도를 마쳤어도 한 비교 조건 전체에서 유효 응답이 0건이면 `state=incomplete`, `finished=false`로 끝나며 명령은 실패를 반환한다. 유효한 형식으로 낸 오답은 유효 응답에 포함한다.
- 토큰 수, 프롬프트 형식, 원문과 잘라낸 문자열의 일치 여부를 검사하다 실패하면 `state=failed`와 해당 문항·모델·오류를 기록한다. 같은 코드·설정에서 재개할 때 검증을 통과해 저장된 요청을 재사용한다. 코드가 달라졌다면 원래 결과 폴더를 보존하고 새 실행 폴더를 사용한다.
- 숫자 노출 검사 7판은 `2000 - 117`의 `117`을 식에 등장한 수로 기록하고, `the answer is 117`을 정답 제시 후보로 표시한다. `the answer is -117`은 음수로 읽는다. 이 검사는 수신 모델의 입력, 출력, 정오 채점에 관여하지 않는다.
