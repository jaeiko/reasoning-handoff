# Reasoning Handoff

명목상 8B급 이하 Qwen·Gemma 추론 모델의 **단일 양방향 trace 전달**을 평가하는 연구용 실행 코드입니다. 실제 매개변수 안전 한도는 등록/적재 시 동일하게 9B입니다. 기존 파일럿은 제공 모델이 생각하고 수신 모델은 추가 생각 없이 답하는 조건입니다. 별도 [통제 비교 v4](docs/protocol-v4.md)는 예측 답만 전달하기, 짧은 추가 생각, 같은 설정의 반복, 예산을 맞춘 온라인 비교를 구현합니다.

교수님의 메일은 수신 모델의 reasoning effort를 **OFF 또는 최소 설정**으로 제어하도록 요청했습니다. OFF만이 유일한 최종 지침이라는 뜻은 아닙니다. v4의 128·512토큰 추가 생각은 우리가 정한 실험 상한이며, 모델 제공자의 공식 minimum 설정을 뜻하지 않습니다. 공식 최소 설정과 허용 정답률 감소 폭은 별도로 확정해야 합니다.

**검증 범위를 구분합니다.** 코드 검사, 실제 GPU에서의 입력·종료 검사, 전체 데이터 완료, 연구 목표 달성은 서로 다른 단계입니다. 실행별 고정 계획·원문·실패·감사 기록을 확인하며, 검사 통과만으로 정확도·비용·시간 개선을 선언하지 않습니다.

**새 통제 비교는 [v4 실행 안내](docs/protocol-v4.md)와 `configs/controlled_qwen3_v4.json`을 사용합니다.** v4는 `python -m handoff.controlled` 전용 실행기를 사용하고 새 출력 폴더에 새 기준선을 만듭니다. 아래의 [출력 제약 v2 안내](docs/smoke-v2.md)와 기존 도우미는 이전 실행 재현을 위해 유지합니다. 기존 설정·실험 폴더를 v4로 바꾸지 않습니다.

- [설계 검토 및 교체 문장](docs/design-review.md)
- [AIME 2025 수식 표기 복원·입력 검증·분리 재실행](docs/aime25-input-repair.md)
- [실험 프로토콜](docs/protocol.md)
- [모델 선정 근거](docs/models.md)
- [일반 추론 데이터셋 후보](docs/datasets.md)
- [서하님 서버 실행 절차](docs/server-runbook.md)
- [Sirius/Backend.AI 스토리지·GPU 세션 설정](docs/backend-ai.md)
- [전달·원문 채점 검수와 로그 확인](docs/auditing.md)
- [답 형식·OFF 출력·노출 탐지 수정과 v2 재실행](docs/smoke-v2.md)
- [같은 출시군 4B·8B 선정, 동시 푸시 검토와 안전한 재실행](docs/model-pair-selection.md)
- [GPU/CUDA 자동 감지와 개인 환경의 Git 제외 범위](docs/environment-profiles.md)
- [Backend.AI 두 문항 확인 뒤 10문항 offline 파일럿으로 확대](docs/pilot-expansion.md)
- [구현 범위·검증 상태](docs/validation.md)

학교와 같은 AIME 30문항·MMLU-Pro 70문항을 허깅페이스에서 받아 양방향으로 이어 푸는 실험은 [고정 시점 온라인·오프라인 실행 안내](docs/fixed-cut-continuation.md)를 따른다.

## GPU 없이 실행 경로 확인

Python 3.11 이상, 권장 3.12. 저장소 루트에서 실행합니다.

```bash
conda activate urp
python -m pip install -e '.[dev]'
python -m pytest -q
handoff run --config configs/pilot_qwen3_4b_8b_v2.json \
  --data tests/fixtures/synthetic.jsonl --output runs/mock \
  --backend mock --stage all
handoff summarize runs/mock --allow-synthetic
handoff audit runs/mock
```

모의 결과는 배관 검사이며 모델 성능이 아닙니다. 실제 데이터셋으로 모의 실험하는 것은 코드에서 차단합니다. 모의 기록에는 시간이 `null`, `synthetic=true`로 저장됩니다.

## 서버에서 첫 실험

저장소 clone 후 **배정받은 GPU 한 대**를 선택한 환경에서 실행합니다. 스케줄러가 지정한 `CUDA_VISIBLE_DEVICES`는 유지합니다. 직접 지정하는 방법은 [서하님 실행 안내](docs/server-runbook.md)를 따릅니다.

```bash
bash scripts/server_setup.sh
bash scripts/run_pilot.sh smoke
```

설치·CUDA·메모리·ON/OFF 템플릿을 자동 점검한 뒤 LogiQA 개발 2문항을 실행합니다. 기본 설정은 출력 제약 v2이며 결과는 `runs/qwen3_4b_8b_v2_logiqa_smoke/`에 저장합니다. 단독 준비 검사를 통과해야 전달을 계속해 28개 기록을 완성합니다. 원문·종료·OFF 준수·채점을 검토한 다음 `bash scripts/run_pilot.sh solo`, `bash scripts/run_pilot.sh handoff` 순서로 개발 10문항(총 140개 기록)을 진행합니다. 온라인은 두 모델이 배정 GPU에 함께 적재될 때 별도 검증합니다.

가중치는 실행할 때 다운로드합니다. GPU가 없으면 CPU 실험으로 자동 전환하지 않습니다. 자동 점검 성공만으로 실제 모델 적재/생성이 성공했다고 기록하지 않습니다. 구체적인 실패 대응·재개·다른 데이터/모델 명령은 실행 안내에 있습니다.

도우미의 네 번째 인수는 데이터셋입니다(생략하면 `logiqa`). 예: `bash scripts/run_pilot.sh smoke configs/pilot_qwen3_4b_8b_v2.json qwen3_4b_8b_v2 mmlupro`. 실행 이름만 바꾸면 데이터셋은 바뀌지 않습니다. Conda가 없는 이미지에서는 [Backend.AI 안내](docs/backend-ai.md)의 venv와 일반 CLI 경로를 사용합니다.

run/setup 도우미는 [GPU 프로필을 자동 선택](docs/environment-profiles.md)합니다. CUDA 12.8은 `gpu-cu128`(PyTorch 2.11.0), CUDA 13.0은 `gpu`(PyTorch 2.14.1) 프로필을 사용합니다. 한 venv에 두 extra를 함께 설치하지 않습니다. 직접 preflight CLI를 쓸 때는 해당 `--dependency-profile`을 명시합니다. 개인 환경과 실험 로그는 이미 Git ignore 대상이며, 공통 지원 프로필은 재현성을 위해 공유합니다.

## 기존 파일럿의 비교

| 조건 | 제공 모델 | 수신 모델 | 목적 |
|---|---|---|---|
| solo_on | 해당 모델 | 없음 | 정상 thinking 기준선 |
| solo_off | 없음 | thinking OFF | 외부 trace 없는 직접 답변 기준선 |
| handoff | thinking ON | thinking OFF | 25/50/75% 전달, 100% 진단 조건 |
| self | 자기 trace | thinking OFF | 50% 재입력 대조군 |
| online_handoff | 고정 생성 토큰 예산 | thinking OFF | 두 모델 상주 조건의 실제 전체 경과 시간 |

SELF는 재시작과 강제 추론 종료가 함께 포함된 대조군입니다. 이를 순수한 재시작 비용으로 해석하지 않습니다.

`configs/pilot_qwen35.json`은 최신 소형 Qwen 후보, `pilot_qwen3.json`은 노션의 기존 모델 쌍, `pilot_gemma4.json`은 Gemma 쌍입니다. `matrix_draft.json`은 확장 설정 예시이며 확정된 본 실험 계획이 아닙니다. 설정별 결과를 섞지 않습니다.

## 결과 저장

`runs/<이름>/manifest.json`에 설정·모델 revision·코드 해시·문항 해시·환경과 GPU 노출 설정을 저장합니다. `plan.json`은 사전 계획한 문항·조건 목록입니다. `records/*.json`에는 프롬프트, 생성 토큰, trace, prefix, 출력, 채점, 시간이 저장됩니다. 기록은 원자적으로 교체되어 중단 후 동일 명령으로 재개할 수 있습니다. 완료 단계는 가중치도 다시 적재하지 않습니다. 한 실행 폴더에는 동시에 한 실행 프로세스만 접근합니다.

요약표는 통째로 미실행된 조건도 0개/누락으로 표시합니다. 누락 조건과 누락 기준선의 정확도·대응 비교는 산출하지 않습니다. 도우미 스크립트는 실행 중 출력과 오류를 `logs/`에 남깁니다.

새 실행은 원본 문항 `data_snapshot.json`, 단계·모델·요청·저장 이벤트 `logs/events.jsonl`, 단계 종료 시 자동 검수 `audit.json`도 저장합니다. 오프라인 전달 기록은 제공 기록의 키/해시를 참조합니다. 새 형식의 요약은 원문 재채점과 전달 검수를 통과해야 생성됩니다. `audit`의 완결성은 예정 기록의 존재 여부이며, 무효 제공 trace나 정상 오답도 기록으로 포함됩니다. [검수 범위와 실패 대응](docs/auditing.md)을 확인합니다.

요약 v2의 `accuracy`는 전체 예정 표본 기준입니다. 정답 표면 일치 제외 분석은 별도 `accuracy_excluding_gold_surface_match`와 대응 진단 필드로 보존합니다. 자동 문자열 일치를 정답 노출의 확정 판정으로 사용하지 않습니다. 구버전 요약과 지표 의미가 달라 버전/분모를 함께 확인해야 합니다.

자료·설정·코드·실행 환경이 바뀌면 새 폴더가 필요합니다. 실패한 제공 trace를 조용히 빼지 않고 기록합니다. 데이터셋, 가중치, 실제 연구 결과, 인증 정보는 Git에 올리지 않습니다.

## 채점 범위

- AIME: `<answer>` 안의 정수만 비교합니다. `062`와 `62`는 동일합니다.
- ZebraLogic·MMLU-Pro·LogiQA·ARC: 선택지 문자열을 비교합니다.
- GSM8K: 숫자를 비교합니다.
- **OlympiadBench: 자료 정규화·생성은 지원하지만 공식 수학 동치 평가기 연결은 미완료입니다.** 답을 문자열만으로 맞다고 판단하지 않고 `correct=null`로 남깁니다. 이 상태의 정답률은 내보내지 않습니다.

정답률은 지정한 출력 형식에 따른 값입니다. 형식 실패율, 추론 태그 재생성률을 함께 확인해야 합니다.

## 기준 문서

[Finishable 수신 free generation 비교](docs/finishable-free-generation.md)는 현재 실험 브랜치에서
같은 송신 내용을 사용하는 `cross_fg`·`self_fg` 조건의 준비, 실패 집계, 기록 재사용과 소규모 검증 절차를 설명합니다.
`finishable_study prepare --receiver-free-generation`으로 선택하며, 기존 실행과 별도 폴더를 사용합니다.

[노션 실험 설계](https://app.notion.com/p/196f4466469e8284adf70106a0f596fa)의 2026-10-22 개정본에 수신 OFF/최소 설정의 구분과 현재 구현 범위를 반영했습니다. [일반 추론 데이터셋 준비](https://app.notion.com/p/401f4466469e80e5ba85f657e26776fc)에는 담당자 검토용 후보·분할·채점·이용 조건을 정리했습니다. 사용자 제공 회의록과 후속 메일을 근거로 하며, 교수님의 설명되지 않은 의도까지 확인한 것으로 간주하지 않습니다.
