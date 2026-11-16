# 일반 추론 데이터셋 조사

우선 고려 조합은 **AIME 2024/2025 + ZebraLogic + MMLU-Pro**다. 이 조합은 *Reasoning that Travels* 선행연구와 직접 비교할 수 있다는 장점이 있다. 데이터셋 자체의 설명은 아래 공식 자료에서 확인했으며, 연구 적합성과 우선순위는 이번 설계에 대한 판단이다. 현재 모델의 성능은 측정하지 않았다.

| 후보 | 평가하는 내용 | 이 연구에서의 활용 | 주의점 | 코드 상태 |
|---|---|---|---|---|
| [ZebraLogic](https://huggingface.co/datasets/WildEval/ZebraLogic) | 단서를 단계적으로 조합하는 격자 논리 퍼즐 (`mc_mode`) | 부분 trace가 추론에 실제로 기여했는지 분석 | 공식 test를 퍼즐 단위 pilot/holdout으로 분리 | 어댑터·고정 HF revision·분할 회귀 검사 구현 |
| [MMLU-Pro](https://huggingface.co/datasets/TIGER-Lab/MMLU-Pro) | 수학 외 지식 기반 추론 (10지선다, 14개 도메인) | 수학 이외 도메인에서 handoff 효과 확인 | 파일럿 validation, 평가 test; 도메인별 결과도 확인 | 어댑터·고정 HF revision 구현 |
| [LogiQA 2.0](https://github.com/csitfun/LogiQA2.0) | 지문·선택지를 이용한 논리적 독해 | 산술 밖에서 양방향 전달과 오류 전파 비교 | 독해 능력·번역 영향도 포함될 수 있다. | 공식 영문 dev/test 준비·채점 구현 |
| [ARC-Challenge](https://huggingface.co/datasets/allenai/ai2_arc) | 초등·중등 수준 과학 질문의 객관식 선택 | 지식과 추론이 함께 필요한 조건으로 확장 | 지식 부족과 추론 전달 실패를 구분하기 어렵다. | validation/test 준비·채점 구현 |
| [StrategyQA](https://github.com/eladsegal/strategyqa) | 여러 사실을 연결해야 하는 짧은 질문 | 상식·다단계 추론으로 추가 확인 | 외부 사실 지식과 검색 유무를 통제해야 한다. 공식 코드의 train/dev 분할은 원 train을 나눈 비공식 분할이다. | 조사 완료, 어댑터 미구현 |
| [ReClor](https://github.com/yuweihao/reclor) | 논리적 독해가 필요한 객관식 문제 | LogiQA와 다른 독해 자료로 견고성 확인 | 공개 개발 자료와 평가 서버 사용 구분이 필요하다. 공식 README는 비상업적 연구 용도를 표시한다. 별도 재배포 허용 범위는 확정하지 못했다. | 조사 완료, 어댑터 미구현 |
| [BIG-Bench Extra Hard](https://github.com/google-deepmind/bbeh) | 더 어려운 다단계 추론 과제 | 천장 효과 관측 시 대체·확장 | 작은 모델에서는 바닥 효과 가능성이 있으므로 파일럿으로 판단한다. | 조사 완료, 어댑터 미구현 |

AIME + ZebraLogic + MMLU-Pro 조합은 수학 고난도 추론, 단계별 제약 조합, 수학 외 지식 추론을 함께 커버한다. 이것은 검증된 성능 순위가 아니라 연구 목적과 분석 가능성에 따른 선택이다.

## 제안하는 소규모 순서

1. 배관 검사: 합성 2문항. 모델 성능에 포함하지 않는다.
2. GPU 파일럿: AIME2024/2025 중 10–20문항, ZebraLogic 10문항, MMLU-Pro 10문항을 검토한다. 이 수는 계획값이며 검정력을 확보했다는 뜻이 아니다.
3. 파일럿에서 종료율·출력 형식·추론 OFF 준수·GPU 시간·정확도 범위를 확인한다.
4. 감당 가능한 고정 평가 표본과 seed 수를 정하고 문항 manifest를 저장한다. 노션의 100–200문항 계획은 이때 자원과 효과의 불확실성을 보고 확정한다.
5. 본 평가 결과를 본 뒤 예산·프롬프트·모델을 다시 고르고 같은 문항을 최종 평가라고 부르지 않는다.

자료는 질문과 정답을 함께 저장하지만, 모델 입력은 `question`만 사용한다. LogiQA·ARC의 선택지 순서는 보존한다. ARC의 숫자 선택지 라벨도 A/B/C/D로 임의 바꾸지 않는다.

MMLU-Pro 준비 단계는 공식 평가 코드와 같이 `N/A` 자리표시자를 뺀다. 남은 보기의 순서를 보존하고, 원래 정답 내용에 새 글자 라벨을 배정한다. 이 방식은 입력 메타데이터의 `source.option_preprocessing`에 기록된다. [공식 평가 코드](https://github.com/TIGER-AI-Lab/MMLU-Pro/blob/f418b116db00b065c2aea046518d8fcf74d39872/evaluate_from_local.py#L51-L61)

ZebraLogic은 공백을 정규화한 `puzzle` 문자열의 SHA-256 정수를 5로 나눈 나머지로 그룹을 고정한다. 버킷 0(대략 20%)은 pilot, 나머지는 evaluation이다. 같은 퍼즐의 여러 질문은 함께 배정된다. 정확한 비율은 데이터에 따라 달라지며 selection seed와 limit은 분할 배정을 바꾸지 않는다. 이후 각 풀 안에서만 seed로 섞어 limit만큼 선택한다. `.meta.json`에 `puzzle_sha256_mod5_v1`, 원본/분할 가용 수와 선택 ID를 저장한다.

ZebraLogic의 원본 정답은 보기 문구다. `prepare`는 정확히 일치하는 보기의 글자를 정답으로 저장하고, 입력 메타데이터의 `source.answer_preprocessing`에 이 변환을 기록한다. 보기 문구를 정답으로 저장한 기존 문항 파일은 `prepare --dataset zebralogic`으로 새로 만든다. `scripts/run_pilot.sh`는 ZebraLogic에서 글자 정답을 담은 새 입력 파일 경로를 사용한다.

이 분리 방식이 없는 구버전 ZebraLogic 파일을 본 평가 holdout으로 재사용하지 않는다. 새 파일명으로 준비하고, 이전에 열어 본 파일럿 문항은 필요하면 별도로 제외한다. 이번 CPU 검사는 분할 로직의 fixture 검사이며, 현재 HF 배포본의 다운로드·스키마 검사를 대신하지 않는다.

## 라이선스·분할 기록

- LogiQA2 공식 저장소는 CC BY-NC-SA 4.0을 명시한다.
- ARC의 사용한 HF 데이터 카드는 CC BY-SA 4.0을 표시한다. 원자료를 저장소에 재배포하지 않는다.
- StrategyQA의 코드 MIT 표기를 모든 데이터 파일의 조건으로 자동 확대하지 않는다. 사용 전에 실제 받을 배포본의 조건을 확인할 계획이다.
- ReClor 공식 README의 다운로드 안내는 비상업적 연구 용도를 표시한다. 별도 재배포 허용 범위·실제 개발 정답과 test 평가 경로를 확인한 뒤 채택한다.
- BBEH 공식 저장소에는 Apache-2.0이 표시되어 있다.

## 수학 자료와 연결

기존 설계의 AIME 2024/2025 개발 자료를 그대로 지원한다. [AIME 2026](https://huggingface.co/datasets/math-ai/aime26)은 30문항인 것을 확인했으며 최종 평가 후보로 분리한다. [OlympiadBench 공식 저장소](https://github.com/OpenBMB/OlympiadBench)와 [HF 배포본](https://huggingface.co/datasets/Hothan/OlympiadBench)은 구분하여 인용한다. OlympiadBench `OE_TO_maths_en_COMP`는 정규화 경로만 구현했으며, 실제 다운로드 cardinality·공식 수학 채점기 연동은 본 평가 전 검증 항목이다. 현재 HF 데이터 서버 메타데이터에서는 674문항을 확인했다. 고정 revision으로 실제 준비한 문항 수와 공식 채점 검증이 완료됐다는 뜻은 아니다.

기존 공개 자료가 모델 학습에 없었다는 보장은 없다. 이번 연구는 절대 성능 순위보다 동일 문항에서 전달 조건이 만드는 변화에 초점을 둘 계획이다.
