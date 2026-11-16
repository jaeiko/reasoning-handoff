# 모델 선정

모델 조합 2026-11-16 업데이트. 주 파일럿은 같은 원본 출시군(Qwen3-2504)의 **Qwen3-4B(S)·Qwen3-8B(L)**다. 공식 Qwen3 공개 목록은 이 출시군의 4B·8B 및 thinking ON/OFF를 지원한다. 확인한 최신 Qwen3.5 소형 목록은 0.8B/2B/4B/9B로 정확한 8B 짝이 없고, Qwen3-2507의 4B 변형에는 대응하는 동일 출시군 8B가 없으며 ON/OFF도 분리되어 있다. ‘가장 최신’보다 **정확한 크기 쌍·출시군 일치·ON/OFF 지원**을 함께 만족시키는 구성을 택했다. [선정 근거](model-pair-selection.md).

| 키 | 공식 모델 | Hub 저장 텐서 수 | 추론 제어 | 위치 |
|---|---|---:|---|---|
| qwen35_4b | [Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B) | 4,659,865,088 | enable_thinking True/False | 교차 세대 보조/이전 실행 |
| qwen3_8b | [Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B) | 8,190,735,360 | enable_thinking True/False | 주 파일럿 (L) |
| gemma4_e2b | [Gemma 4 E2B](https://huggingface.co/google/gemma-4-E2B-it) | 5,123,178,051 | enable_thinking True/False | 2차 |
| gemma4_e4b | [Gemma 4 E4B](https://huggingface.co/google/gemma-4-E4B-it) | 7,996,156,490 | enable_thinking True/False | 2차 |
| qwen3_1_7b | [Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B) | 2,031,739,904 | enable_thinking True/False | 기존 설계 호환 |
| qwen3_4b | [Qwen3-4B](https://huggingface.co/Qwen/Qwen3-4B) | 4,022,468,096 | enable_thinking True/False | 주 파일럿 (S) |

수치는 [HF 모델 API](https://huggingface.co/docs/hub/api)의 각 저장소 `safetensors.total`을 확인한 값이며, 고정 revision은 `handoff models`로 확인한다. 모델 명칭, 유효 매개변수 수, 저장 텐서 수, 공유 가중치를 한 번만 세는 적재 매개변수 수는 구분한다. GPU 실행 시 `sum(p.numel())`도 기록한다. 명목상 8B인 Qwen3-8B를 허용하도록 등록 크기와 실제 적재 크기 모두 `MAX_MODEL_PARAMETERS = 9,000,000,000`의 동일 안전 한도로 검사한다. 표의 저장 텐서 수를 실제 계산량 또는 텍스트 전용 유효 매개변수로 해석하지 않는다.

Gemma의 E는 effective를 뜻하며 E2B/E4B를 총 2B/4B 모델로 취급하면 잘못된 체급 비교가 된다. 공식 문서는 embeddings 포함 약 5.1B/8B로 설명한다. [Gemma 모델 카드](https://huggingface.co/google/gemma-4-E4B-it)

Qwen3-8B는 저장 텐서 수 8,190,735,360으로 초기 엄격한 8B 조건을 초과해 제외했으나, 교수님 지시에 따라 4B·8B 조합으로 확정하면서 9B 이하로 한도를 조정하고 등록했다. 35B-A3B 같은 MoE 모델은 활성 매개변수가 작더라도 허용하지 않는다.

Gemma 이름의 `-it`만으로 일반 비추론 모델이라고 제외하지 않는다. 이 후보는 공식 thinking 기능이 있는 모델이다. 반대로 일반 Gemma 3 Instruct에 생각하라고 지시하는 것은 이 연구의 추론 모델 선정 근거로 사용하지 않는다. DeepSeek-R1-Distill의 추론 기능이 있다고 해서 Qwen3의 OFF 스위치를 그대로 사용할 수도 없다.

## 검증 수준

여섯 모델의 고정 revision에서 토크나이저를 실제 다운로드하여 ON/OFF 렌더링 차이, 닫힌 trace 주입 위치, 추론·답변 분리 검사를 통과했다. 이후 RTX A5000에서 Qwen3.5-4B/Qwen3-8B의 v1 단독 2문항 결과를 검토했고, 순차 적재는 가능했지만 형식 위반·미완결 추론·OFF의 서술형 풀이를 관찰했다. 이를 보완한 [출력 제약 v2](smoke-v2.md)의 실제 GPU 준수율·완결률과 다른 모델/동시 적재는 별도 검증 대상이다.

`scripts/check_templates.py`는 가중치를 내려받지 않는다. 이 검사와 GPU 생성 검사를 구분한다. 모델별 공식 권장 샘플링과 공통 파일럿 설정의 차이는 [프로토콜](protocol.md)에 적었다.

동일 계열과 교차 계열의 차이에는 학습 방식·모델 크기·구조·토크나이저가 함께 영향을 줄 수 있다. 소수 모델 쌍의 결과를 모든 Qwen·Gemma의 ‘계열 자체 효과’로 일반화하지 않을 계획이다.
