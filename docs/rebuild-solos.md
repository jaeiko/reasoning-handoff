# 단독 원문을 보존한 전달량 수정 재실행

절단 방식만 변경되고 생성 설정·모델 revision·문항·실행 환경·풀이 생성 코드가
같은 경우에만 기존 단독 ON/OFF를 재사용한다. 이식과 자기 풀이 재입력 답변은
재사용하지 않는다. 새 출력 폴더에서 원래 토큰으로 전달문을 다시 만들고
수신 모델을 새로 실행한다. 누락된 단독 기록은 새 실행에서 이어 생성한다.

`rebuild-solos`는 원본의 실행 잠금, 원문 재채점, 모델 및 환경, 생성 코드의
구문 구조를 검사한다. 코드 비교에서 제외하는 것은 절단 함수와 검토한
실행 조정·설정 검증 함수다. 나머지 생성 코드가 다르면 가져오기를 중단한다.
생성 토큰을 고정 토크나이저로 해독해 원문 및 저장된 풀이와 대조한다.

빈 풀이와 상한 미완결도 함께 가져온다. 실패한 문항만 골라 다시 생성하지 않는다.
원래 입력·출력 토큰과 생성 시간을 보존하므로 제공 비용이 0으로 바뀌지 않는다.
각 재사용 기록에 `generation_origin`을 남기고 요약에 `reused_generation_records`를
기록한다. 기존 실행 폴더를 수정하지 않는다. 새 결과에는 원본 단독 JSON과
원본 manifest 사본도 포함해 보관 위치가 달라져도 파일 내용으로 출처를 확인한다.
원본 실행이 여전히 같은 위치에 있으면 원본 파일도 추가 대조한다.

```bash
python -m handoff.cli rebuild-solos --source /old-suite/mmlupro \
  --source-code /pinned-old-checkout --config configs/pilot_qwen3_4b_8b_context.json \
  --output /new-suite/mmlupro
bash scripts/run_rebuilt_offline.sh /new-suite/mmlupro
```

세 데이터셋을 순서대로 재실행하려면 다음 명령을 쓴다. 새 suite는 존재하지 않아야 한다.
기존 입력을 그대로 사용하므로 문항을 다시 선정하지 않는다.

```bash
bash scripts/run_offline_suite.sh /new-suite /runs/.controlled-pilot.lock \
  /old-suite /pinned-old-checkout
```

MMLU-Pro 70문항은 단독 280건을 확인한 뒤 이식·자기 재입력 700건을 다시 만든다.
AIME 30문항은 단독 120건을 확인한 뒤 이식·자기 재입력 300건을 다시 만든다.
이 숫자는 무효 제공 기록을 포함한 예정 기록 수다. ZebraLogic은 중단 시점까지
저장된 단독 기록을 확인하고, 나머지 단독 생성과 전체 이식 단계를 수행한다.

이 실행은 `sentence_budget`의 요청 상한 실험이다. 문장 끝을 맞추므로 실제 비율은
요청보다 작을 수 있다. 빈 풀이, 의미상 정답 노출과 모델 반복을 해결하는 변경은 아니다.
새 이식 정확도와 시간은 실제 수신 기록이 생긴 뒤 판단한다. 기존 단독 측정과
새 이식 측정의 시점 차이 및 같은 하드웨어의 변동도 해석에 함께 적는다.
