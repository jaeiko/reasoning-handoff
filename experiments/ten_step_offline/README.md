# 오프라인 10단계 풀이 전달 (LogiQA · ZebraLogic)

학교 GPU 실험(`experiment/school-gpu-measurement-v7`의 `experiments/school_gpu_20261129`)의
10단계 방식을 LogiQA와 ZebraLogic용 오프라인 실험으로 옮긴 별도 실험입니다.
`src/handoff`는 라이브러리로만 쓰고 수정하지 않습니다. 기존 LogiQA 파이프라인
(online 토큰 상한, offline 25/50/75/100%, free generation)의 코드와 fingerprint는 그대로입니다.

## 무엇을 하는가

1. **제공 모델(solo_steps)**: 문제 지시문 뒤에 학교 코드의 `STEP_REQUEST`를 그대로 붙입니다.
   생각 안에서 `Step N:` … `[END STEP N]` 형식으로 정확히 10단계를 쓰라는 지시입니다.
2. **자르기**: 저장된 생각 토큰을 처음부터 다시 읽으면서 `]`가 들어간 토큰마다 학교 코드와 같은
   검사(`StepBoundaries`)를 합니다. N단계 자르기는 `[END STEP N]`까지(뒤 공백 포함)입니다.
   학교 코드는 생성 도중 실시간으로 수신을 호출했고 그동안 난수 상태를 보존하므로,
   자르는 내용은 같고 단계별 시간 측정만 없습니다.
3. **수신**: 수신 모델은 `STEP_REQUEST` 없는 일반 지시문을 받습니다(학교 코드와 동일).
   | 조건 | 제공 → 수신 | 단계 | 수신 방식 |
   |---|---|---|---|
   | `handoff` | 다른 모델 | 1~10 | 생각을 닫고 바로 답 (force) |
   | `self` | 같은 모델 | 5 | force |
   | `handoff_fg` | 다른 모델 | 1~10 | 열린 생각 안에서 이어 쓰고 스스로 닫음 (free generation) |
   | `self_fg` | 같은 모델 | 5 | free generation |

   free generation의 생각 상한·답 예약(64토큰)·실패 처리는 기존 `handoff_fg`와 같은 함수를 씁니다.
4. **기준선**: 같은 지시문 버전의 `solo_on`(10단계 지시 없음)과 `solo_off`. `solo_steps`와
   `solo_on`을 비교하면 10단계 지시가 정답률을 바꿨는지 볼 수 있습니다.

## 단계를 못 만든 경우

run은 멈추지 않고, 마지막으로 완성된 단계 다음부터를 `step_unavailable`로 기록합니다
(정답 수에는 오답으로 포함, 전달된 것만의 정답률은 따로 집계).

| 사유 | 의미 |
|---|---|
| `source_trace_empty` | 생각을 열자마자 닫음 (LogiQA 5188·8B 같은 경우) |
| `source_trace_invalid` | 생각 구간을 찾을 수 없음 |
| `malformed_or_out_of_order_step_marker` | 번호 순서·짝·빈 단계·줄 위치 오류 |
| `model_context_limit_before_step` | 토큰 상한에 먼저 도달 (그 전에 완성된 단계는 사용) |
| `donor_closed_before_requested_step` | 10단계 전에 스스로 생각을 닫음 |

## 설정 (`config_qwen3_4b_8b.json`)

모델·seed·샘플링·토큰 상한(32,768/2,048)·finite 답 형식은 `pilot_qwen3_4b_8b_v2_fg.json`과 같습니다.
다른 점은 **prompt_version 3**입니다. 학교 10단계 실험이 쓴 버전으로, v2의
"explanations, reasoning steps … 출력 금지" 문장이 빠져 있어 10단계 지시와 충돌하지 않습니다.
기준선(solo_on/solo_off)과 수신도 모두 v3이라 이 실험 안의 비교는 같은 지시문 기준입니다.
기존 v2 LogiQA run과 수치를 직접 섞지 마세요.

## 규모 (데이터셋당 100문항, seed 1개)

| 항목 | 건수 |
|---|---|
| solo (solo_steps·solo_on·solo_off × 2모델) | 600 |
| force (handoff 2방향 × 10단계 + self 2모델 × 1단계) | 2,200 |
| free generation (같은 개수) | 2,200 |
| 합계 | 5,000 |

## 실행 (GPU는 직접 시작할 때만 사용됩니다)

```bash
bash experiments/ten_step_offline/run.sh logiqa 100
bash experiments/ten_step_offline/run.sh zebralogic 100
# GPU 두 개면 동시에:
CUDA_VISIBLE_DEVICES=0 nohup bash experiments/ten_step_offline/run.sh logiqa 100 > /dev/null 2>&1 &
CUDA_VISIBLE_DEVICES=1 nohup bash experiments/ten_step_offline/run.sh zebralogic 100 > /dev/null 2>&1 &
```

문항은 기존 LogiQA 파일럿과 같은 규칙(`prepare --partition pilot --seed 20261022 --limit n`)으로 만듭니다.
LogiQA 100은 기존 `data/pilot_logiqa_100.jsonl`과 같은 문항입니다. ZebraLogic은 퍼즐 단위로
나눈 pilot 묶음에서 뽑으므로 같은 퍼즐의 문항이 여러 개 들어갈 수 있습니다(결과는 퍼즐 단위로 묶어 해석).
결과는 `runs/<label>/`에 쌓이고, 같은 label로 다시 실행하면 저장된 기록은 건너뜁니다.
`audit.json`은 저장된 자르기를 원래 토큰에서 다시 계산해 대조하고, `summary.json`은 조건·방향·단계별
정답률, 제공 모델의 단계 완성 분포, free generation과 force의 짝 비교를 담습니다.

## 학교 코드와 다른 점

- 실시간이 아니라 오프라인: 단계별 시간 측정이 없습니다. 제공 모델은 10단계 뒤에도 멈추지 않고
  답까지 쓰므로 `solo_steps` 자체의 정답률도 얻습니다.
- 학교 코드의 `off_A`(tag_only)/`off_B`(stop_instruction) 대신 기존 LogiQA 파이프라인의
  force 형식(`<think>\n{prefix}\n</think>\n\n`)과 free generation을 씁니다.
- online 토큰 상한 실험은 포함하지 않습니다.
