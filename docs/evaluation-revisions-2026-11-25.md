# 2026-11-25 URP 평가 코드 재검증과 수정 기록

검증 기준은 로컬 reasoning-handoff의 0be9135b와 sky1710의 [코드 설계 검증](https://app.notion.com/p/420c8e9300f281a0a9a7e88af09932b2), [실험 설계 명세](https://app.notion.com/p/422c8e9300f28172bd6bc2de4d377c0f)다.

## 11/25 팀 논의 재점검

**LogiQA에 교수님 문장이 실제로 들어갔는지는 미확인이다.** 로컬 URP 폴더에서 숨김·Git 제외 파일까지 점검했으나 해당 실행의 manifest와 문항별 records를 찾지 못했다. 팀이 공유한 8B→4B 오프라인 정확도는 전달 비율 25·50·75·100% 순서로 63·65·68·71%다. 75%의 68%와 4B solo-ON의 67%가 같은 비노출 문항에서 나온 수치인지, 몇 문항에서 정오가 바뀌었는지, 시간·토큰을 절약했는지는 원기록과 노출 판정이 필요하다. [팀 논의 원문](https://app.notion.com/p/423c8e9300f2816088d4f56ab24450b9) · [실험일지](https://app.notion.com/p/2a3c8e9300f282e4941281e0caf98e67)

| 팀 우선순위 | 확인 결과 |
|---|---|
| ① LogiQA의 종료 지시 문장 | 구 Qwen3 실행기의 기본 전달은 닫는 태그만 붙인다. 현재 v4에서 종료 지시를 따로 붙이는 조건은 B다. v4의 고정 데이터셋 목록에는 LogiQA가 없다. 과거 LogiQA 결과에 A/B를 표시하려면 당시 수신 프롬프트를 확인해야 한다. |
| ② 추론 OFF 대상 | 10/30 설정표의 강제 전달 조건은 **제공 모델 ON, 수신 모델 OFF**다. 이때 수신 모델은 전달받은 풀이를 보고 즉답한다. 수신 모델에 추가 풀이 예산을 주는 조건은 별도의 실험이다. OFF를 지시한 이유에 대한 교수님의 직접 발언은 확인되지 않았다. [10/30 회의록](https://app.notion.com/p/28fc8e9300f2839c97a681a191ec81da) |
| ③ 비노출 정확도·토큰·시간 | 비교기의 `reviewed_clean` 표에서 모든 선택 조건과 seed에 공통인 사람이 검수한 비노출 문항만 집계한다. `accuracy_by_group`과 `cost_by_group`의 분모가 같다. 각 조건의 입력·출력·총 토큰 평균, 시간 평균, 측정 건수를 볼 수 있다. 시간 누락이 하나라도 있으면 해당 평균은 `null`이다. |
| ④ 내부 프롬프트 | 아래 도구가 저장된 제공·수신 프롬프트 대표 사례와 원본 파일 경로를 낸다. 오프라인은 전달 기록에 연결된 제공 원문을 찾는다. 실행 계획 건수, 기록 누락, 수신 요청 미저장, 확인한 A/B 건수도 함께 출력한다. |
| ⑤ self 50% | 구 Qwen3 실행 설정의 `self_ratios`와 기본 v4 오프라인의 `offline_self`에 있다. 기본 v4의 `short_ratio`는 0.5다. 고정 prefix 파일럿은 설정한 비율들을 사용한다. 전환 A/B 전용과 오프라인 B 전용 계획은 self를 생성하지 않는다. 원기록 점검기의 `self_50_planned`와 `self_50_with_saved_request`로 실제 실행 범위를 구분할 수 있다. |
| ⑥ 발표 일정 | 팀이 적은 11/25(수) 내부 점검 → 11/26(목) 아침 PPT → 11/27(금) 발표 순서다. 발표에 사용할 LogiQA의 B 여부와 비노출 성능·비용 수치는 원자료 확보 전까지 미확인이다. |

**수신 프롬프트 A/B 재검증.** 현재 v4에서 `--transition-ab`로 합성 문항 2개를 Qwen3 4B→8B와 8B→4B 양방향으로 실행하고 저장된 수신 요청 16건을 대조했다. 온라인·오프라인 각각 A 4건은 전달 풀이 뒤에 바로 `</think>`가 왔고, B 4건은 같은 위치에 지정 영어 문장이 정확히 한 번 들어간 뒤 태그가 닫혔다. 기본 v4의 수신 즉답 전달은 A 방식이고, `--offline-b-only`의 오프라인 전달은 B 방식이다. [실험 설계 명세](https://app.notion.com/p/422c8e9300f28172bd6bc2de4d377c0f)

### E15 · NoThinking 단독 기준선

10/30 회의록은 Solo-OFF의 실제 템플릿을 확인하고, 논문 방식의 더미 thinking 블록을 별도 기준선으로 비교하도록 기록했다. Qwen3 Solo-OFF는 빈 블록을 사용한다. 새 조건에서는 모델이 답을 쓰기 전에 다음 블록을 입력에 미리 채운다. 제공 모델 호출은 0회이고 문항·수신 모델·seed·답변 예산·채점은 같은 실행의 Solo-OFF와 같다. 이 비교는 논문 §3.1의 입력 문구를 URP의 즉답 조건에서 검증한다. 원 논문의 모델과 자유 풀이 출력까지 재현한 성능 실험은 별도로 다뤄야 한다. [10/30 회의록](https://app.notion.com/p/28fc8e9300f2839c97a681a191ec81da) · [NoThinking 논문 §3.1](https://arxiv.org/html/2504.09858v1#S3.SS1)

```text
<think>
Okay, I think I have finished thinking.
</think>
```

| 실행 경로 | 사용법과 결과 |
|---|---|
| 현재 v4 | 새 실행의 `handoff.controlled prepare`에 `--nothinking-baseline`을 붙인다. 각 문항·seed·모델에 `kind=solo_nothinking`, 수신 예산 0인 행이 생긴다. 공통 문항 비교에서 `kind=solo`·수신 예산 0과 구분된다. A/B 검수표의 `solo_no_thinking`은 기존 빈 블록 행이고 `solo_nothinking_prefill`이 새 문장 행이다. |
| 구 실행기·LogiQA | 새 실행에 사용할 JSON 설정에 `"nothinking_baseline": true`를 넣는다. 오프라인 `solo_nothinking`, 온라인 `online_solo_nothinking`이 각각 같은 시간 측정 방식의 Solo-OFF와 별도로 기록된다. |

두 실행기 모두 기본 설정은 기존 계획을 사용한다. 프롬프트의 문장은 입력 토큰에 포함된다. 모의 실행에서 두 모델의 단독 요청에 문구가 한 번씩 들어갔고, handoff A/B에는 이 문구가 들어가지 않음을 검증했다. 이 기준선의 실제 GPU 성능과 과거 LogiQA 수치는 미확인이다.

### 이번에 수정한 코드

- **온라인 생성** — 구 실행기에서 제공 모델이 풀이를 닫지 않고 예산보다 일찍 종료된 경우를 재현했다. 이제 해당 건을 `donor_early_stop` 실패로 저장하고 수신 요청을 건너뛴다. 과거 기록에서도 이 상태를 식별해 엄격 평가에서 제외한다.
- **온라인·오프라인 A/B 분석** — 같은 문항과 seed여도 온라인 제공 모델이 두 번 생성한 내용은 달라질 수 있다. 이제 실제 전달문과 제공 토큰 또는 원기록 참조가 일치해야 종료 문장 효과의 공통 비교에 포함한다. 제외 근거는 `different_source_trace` 등에 남긴다.
- **온라인·오프라인 비용과 전이** — 온라인은 제공·수신 토큰과 관측 시간을 사용한다. 오프라인은 원래 제공 풀이 생성 비용을 전부 포함하고 따로 측정한 제공·수신 처리 시간을 합산한다. 오프라인 요약에서 누락된 수신 생성 시간이나 절단 시간을 0초로 더하던 경로도 수정했다. `paired_vs_first[].changed_answers`에는 기준선 오답→정답(`gained`)과 정답→오답(`lost`)의 문항 ID·seed가 남는다. 두 방향의 건수를 해당 표의 `n_item_seeds`로 나누면 전체 비교 쌍 중 각 방향의 비율을 얻는다.
- **숫자 정답 노출** — 정답이 12일 때 문장 끝의 `12.`를 놓치고 `-12`를 12로 세던 사례를 수정했다. 새 실행은 탐지기 v3을 기록하고 과거 감사는 당시 탐지기 기준을 사용한다. 자동 일치와 사람의 비노출 판정을 별도로 보존한다.

저장소 루트에서 `RUN`을 실제 실행 폴더로 지정한다. 첫 명령은 계획 및 저장 요청을 읽고 대표 사례를 JSON으로 출력한다. Qwen 수신 프롬프트에서 전달 원문 뒤, 닫는 태그 앞에 지시 문장이 추가된 경우만 B로 센다. 전달 원문 자체가 지시 문장으로 끝나면 별도로 표시한다. `code_revision`이 없는 구 기록은 저장된 `code_digest`까지 확인할 수 있다. 두 번째 명령은 원기록 감사 후 선택 가능한 비교 조건을 표시한다.

```bash
PYTHONPATH=src python -m handoff_analysis.prompts "$RUN" > logiqa-prompts.json
PYTHONPATH=src python -m handoff_analysis.compare "$RUN"
```

**방향성 논의.** 온라인 AIME의 두 조건이 모두 1/30이었다는 팀 집계만으로는 낮은 정확도의 원인을 토큰 상한으로 확정할 수 없다. 같은 문항에서 제공·수신 종료 사유와 예산별 정오 변화를 봐야 한다. 크기 효과 비교는 현재 Qwen3 4B·8B 조합이 대상이다. 서로 다른 계열 조합과 `<plan>`·`<relation>` 같은 의미 단위 절단은 후속 실험이다. 전이 분석은 이번 공통 비교표에서 양방향으로 확인할 수 있다. [팀 논의](https://app.notion.com/p/423c8e9300f2816088d4f56ab24450b9)

## 재현하고 확인한 차이

| 항목 | 원래 동작 | 수정 방향 |
|---|---|---|
| D1·D2 실패 분모 | 구 실행기는 invalid_source를 기록한다. v4는 unavailable을 저장하고 두 정확도 모두 계획 건수로 나눈다. | 계획 대비 성과와 공통 유효 응답의 정확도를 함께 기록하고 실패 이유를 센다. |
| D3 절단 | sentence_budget은 예산 이내에서 절단한다. 같은 50% 조건에서도 실제 전달량이 달라진다. | 요청 비율 옆에 원본 토큰 수 기준 실제 전달 비율 분포를 표시한다. |
| D4 채점 | 구 실행기 v1과 v2/v3의 정답 형식 기준이 다르다. | 계획 당시 점수와 원문에서 같은 엄격 기준으로 평가한 결과를 구분한다. |
| D5 노출 | 정답 B를 배제하는 문장도 (B)를 언급하면 표면 일치다. 숫자형 정답의 일치는 현재 탐지기에서 모두 mention이다. | 자동 판정은 민감도 분석으로 제시하고, 검수된 clean prefix를 연구 비교에 사용한다. |
| D6–D8 공통 비교 | 구 실행기의 한 쌍 안에서는 문항이 맞지만 조건별 제외 집합은 서로 다르다. Solo 단독 행에는 전달 prefix가 없다. | 둘 이상의 명시한 조건에 같은 문항·seed 집합을 적용한다. 검수 누락, 실패, 전부 제외된 경우를 드러낸다. |

## 기존 결과를 다시 평가하는 방법

저장소 루트에서 `PYTHONPATH=src python -m handoff_analysis.compare`를 사용한다. 패키지를 설치한 환경에서는 같은 명령을 `handoff-compare`로 실행할 수 있다. 인자로 실행 폴더만 주면 고정 계획에 있는 조건 목록을 출력한다. 첫 번째 그룹이 paired 차이의 기준선이다.

다음은 구 실행기의 Qwen3-8B Solo-OFF와 두 전달 비율을 같은 문항에서 비교하는 예다. `RUN`은 실제 실행 폴더로 지정한다.

```bash
RUN=runs/mmlupro
groups=(
  --group '{"dataset":"mmlupro","condition":"solo_off","receiver":"qwen3_8b"}'
  --group '{"dataset":"mmlupro","condition":"handoff","provider":"qwen3_4b","receiver":"qwen3_8b","ratio":0.25}'
  --group '{"dataset":"mmlupro","condition":"handoff","provider":"qwen3_4b","receiver":"qwen3_8b","ratio":0.5}'
)
PYTHONPATH=src python -m handoff_analysis.compare "$RUN" "${groups[@]}" --export-review review.jsonl
```

검토자는 각 문항·prefix를 읽고 `decision`에 `clean`, `exposed`, `uncertain` 중 하나를 쓰고 `reason`에 근거를 적는다. 한 번 내보낸 검토표에는 같은 문항의 동일한 전달문이 한 번만 들어간다. 판정은 실행 fingerprint, 문항과 전달문에 연결된다. 작성한 검토표로 돌리면 공통 평가표를 얻는다.

```bash
PYTHONPATH=src python -m handoff_analysis.compare "$RUN" "${groups[@]}" --review review.jsonl > comparison.json
```

| 출력 | 해석 |
|---|---|
| `groups[].recorded_pipeline_accuracy` | 저장된 프로토콜 채점 기준의 전체 계획 대비 정답률. 생성 불가도 계획 건수에 포함한다. |
| `strict_pipeline_accuracy`, `outcome_counts` | 엄격한 형식·종료·품질 기준을 충족한 정답 수를 계획 건수로 나눈 값과 상호 배타적인 결과별 건수. 원인이 겹치는 경우 세부 사유도 별도로 센다. |
| `common_cohorts.reviewed_clean` | 주 비교. 모든 선택 조건과 모든 계획 seed에서 유효한 응답이 있고, 모든 전달문이 사람이 검수한 clean인 문항 집합. 결과의 적용 범위는 여기에 남은 문항이다. |
| `valid`, `surface`, `selection` | 각각 유효 응답 공통 집합, 표면 일치 제외, 답 선택 후보 제외를 적용한 민감도 분석. 선택 후보 비교는 객관식에서만 출력한다. |
| `n_questions`, `n_item_seeds`, `excluded_item_reasons` | 공통 문항 수, 실제 비교 반복 건수, 문항별 제외 근거. 조건 하나 또는 seed 하나라도 실패하면 그 문항을 모든 그룹에서 함께 뺀다. |
| `paired_vs_first` | 같은 문항과 seed에서의 정확도 차이와 paired bootstrap 구간. 문항 안에서 seed를 먼저 평균하고 ZebraLogic은 퍼즐 묶음으로 재표집한다. |
| `actual_ratio` | 전달에 성공해 cut이 저장된 기록의 실제 비율. 무관 대조군의 분모는 그 대조 trace의 원본 길이다. 동일 토큰 길이 여부는 원기록의 `matched_target_tokens`로 확인한다. |

미채점 과제의 정답률, 공통 문항이 0개인 비율, 선택한 조건에 미저장 기록이 있는 공통 비교는 `null`로 표시한다. Solo 단독 행의 노출 제외 정확도도 `null`이다. 두 실행기의 기존 전체 성공률은 계속 볼 수 있다. 구 기록의 엄격 채점은 생성 원문에서 다시 계산한다. 같은 채점을 적용해도 프롬프트·모델·입력 버전 차이는 별도로 통제해야 한다.

### 고정한 과거 v4 결과

v4는 실행 당시의 Git 커밋·코드 해시·지정 세션을 검증한다. 이전 커밋의 실행은 해당 소스 체크아웃을 먼저 불러오고 이번 비교 모듈을 함께 사용한다. 아래 변수는 두 체크아웃의 실제 절대 경로다. 기존 v4 감사가 실행되므로 실제 모델 기록에는 해당 tokenizer와 실행 환경이 필요하다.

```bash
PYTHONPATH="$ORIGINAL_CHECKOUT/src:$UPDATED_CHECKOUT/src" python -m handoff_analysis.compare "$RUN"
```

## 고정 prefix 오프라인 파일럿

`--pilot-donor-seed`로 별도 실행을 준비한다. 송신 seed는 수신 seed 목록과 달라야 한다. `--pilot-limit`은 원본 입력 파일의 해시와 문항 수를 검증한 다음 데이터셋별로 ID 해시 순서에서 문항을 선택한다. 결과에 따라 문항을 바꾸는 일을 막기 위해 계획에 문항 ID와 seed를 저장한다. 무관 대조군은 선택한 데이터셋의 다른 문항에서 정하고, ZebraLogic에서는 다른 퍼즐에서 정한다.

```bash
PYTHONPATH=src python -m handoff.controlled prepare \
  --inputs data/controlled --config configs/controlled_qwen3_v4.json \
  --datasets mmlupro --pilot-donor-seed 101 --pilot-limit 4 --output runs/fixed-prefix-pilot
PYTHONPATH=src python -m handoff.controlled run runs/fixed-prefix-pilot
```

`--inputs`는 기존 v4에서 검증한 JSONL과 메타데이터 파일이 있는 경로다. 예시의 기본 설정은 송신 2종, 수신 seed 3개, 수신 예산 0·128·512·full, 전달 비율 4개다. 무관 대조군의 비용은 실제로 넘긴 trace의 제공자 비용과 수신 비용을 포함하며, 길이 기준 trace를 생성하는 비용은 별도다. 4문항이면 송신 기준선 8건을 포함해 **1,064건**이다. 10회 재표집을 하려면 준비 전에 설정의 `seeds`를 서로 다른 정수 10개로 지정한다. `full`은 설정과 남은 문맥 안에서 가능한 최대 예산이고 최종 답에는 유한 형식 제약이 적용된다.

| 적용한 제안 | 동작 |
|---|---|
| E1·E9 답 분포와 방향 | 문항·제공 모델별 송신 trace 하나를 고정한다. 같은 수신 모델·예산·비율에서 SELF를 첫 그룹, 다른 모델의 trace를 두 번째 그룹으로 뽑으면 `stability_by_group`에 문항별 답 히스토그램, 엔트로피(bit), 최빈 답 비율이 나온다. `entropy_difference_vs_first_bits`는 그 공통 문항에서 평균한 H_off − H_on이다. |
| E2 즉답·이어 풀기 | 모든 설정 비율에서 수신 예산 0, 설정한 양수 예산, full을 교차한다. 같은 송신 원문의 같은 cut을 사용한다. |
| E3·E4 노출과 내용 대조 | 사람의 노출 판정을 정확도와 H에 같이 적용한다. 예측 답만 전달하는 대조군과, short_ratio에서 송신 토큰 수와 수신 입력 토큰 수가 원래 조건과 같은 무관 trace를 지원한다. 다른 문항이 없거나 너무 짧거나 내용이 동일하거나 토큰 길이가 맞지 않으면 실행 불가 사유를 저장한다. |
| E8 정답 첫 등장 | 자연 종료한 `pilot_source` 기록의 `first_appearance`에 표면 일치와 답 선택 후보가 각각 처음 완전히 보이는 원본 토큰 위치와 비율을 기록한다. 자동 탐지 기준이며 근거 미발견은 `null`이다. |

예를 들어 다음 조건 순서에서 SELF가 H_on이고 다른 제공자가 H_off다. 공통 유효 응답 표는 바로 사용할 수 있고, 주 비교에 사용할 검수표는 같은 명령에 `--export-review`, 검수 후에는 `--review`를 붙여 연결한다.

```bash
PYTHONPATH=src python -m handoff_analysis.compare runs/fixed-prefix-pilot \
  --group '{"kind":"offline_self","receiver":"qwen3_8b","receiver_budget":0,"ratio":0.5}' \
  --group '{"kind":"offline_trace","receiver":"qwen3_8b","receiver_budget":0,"ratio":0.5}'
```

## 검증 결과와 남은 연구 항목

- 회귀 테스트 16개에서 구 실행기와 v4의 생성·감사·집계, 검수표 왕복, 조건·seed 공통 분모, 엔트로피, 대조군 길이와 첫 등장 토큰 위치를 확인했다. 11/25 팀 논의 재점검에서 저장 프롬프트 구별, 온라인 조기 종료, 서로 다른 제공 원문 제외, 비용 누락, 숫자 노출, 정오가 바뀐 문항 추적을 함께 검증했다. NoThinking 검증은 빈 Solo-OFF와의 입력 차이, 전달문으로 잘못 집계되는지, 원문 누락 감사와 결과표 분리를 포함한다. 구 실행기에서 기존 단독 기록의 풀이를 새로 잘라 썼다면 새 절단 시간이 없어 전체 시간은 `null`이다.
- 별도 합성 호환성 실행에서 변경 전 커밋의 구 실행기 기록 28건을 당시 탐지기 v2 기준으로 감사하고 v3 기준으로 다시 분석했다. 같은 커밋의 v4 기록 20건을 당시 코드로 감사하고 새 비교기로 읽었다. 현재 코드로 기본 v4 20건, 전환 A/B 16건, 오프라인 B 8건을 생성·감사한 뒤 공통 문항 비교까지 확인했다.
- 구 실행기의 채점 설정은 프롬프트 버전에 연결돼 있다. 이번 변경은 과거 결과를 공통 strict 기준으로 재채점하는 후처리다.
- E5 난이도 층화, E7 반복 원인 분류, E6·E13 예약 실험의 실제 완료 여부와 과거 기준선 상충은 원기록 대조가 남는다. E10–E12 교차 계열·시간 회복 곡선·입력 로그확률, E14·E16–E19 확장 실험, E15의 실제 GPU 측정, commitment fraction과 문장 셔플 대조군도 후속 항목이다.
- 이번 검증 환경은 macOS 기본 Python 3.9다. 프로젝트 권장 Python 3.12의 전체 pytest 스위트와 모델·GPU 실측은 수행하지 못했다. 합성 검증값은 성능 추정에서 제외한다.
