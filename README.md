# Reasoning Handoff

8B 이하 Qwen·Gemma 추론 모델의 **단일 양방향 trace 전달**을 평가하는 연구용 실행 코드입니다. 현재 구현은 제공 모델 thinking ON, 수신 모델 thinking OFF인 **파일럿 조건**입니다.

교수님의 메일은 수신 모델의 reasoning effort를 **OFF 또는 최소 설정**으로 제어하도록 요청했습니다. OFF만이 유일한 최종 지침이라는 뜻은 아닙니다. 공식 최소 설정은 모델별 지원과 의미를 확인한 뒤 별도 조건으로 검토하며, 현재 코드에는 구현되어 있지 않습니다. 작은 출력 상한을 공식 minimum 설정으로 취급하지 않습니다. 본 실험 조건은 아직 확정되지 않았습니다.

**현재 상태: CPU 검증을 마친 파일럿용 구현. 실제 GPU 생성·속도·정확도는 아직 측정하지 않았습니다.**

- [설계 검토 및 교체 문장](docs/design-review.md)
- [실험 프로토콜](docs/protocol.md)
- [모델 선정 근거](docs/models.md)
- [일반 추론 데이터셋 후보](docs/datasets.md)
- [서하님 서버 실행 절차](docs/server-runbook.md)
- [구현 범위·검증 상태](docs/validation.md)

## GPU 없이 실행 경로 확인

Python 3.11 이상, 권장 3.12. 저장소 루트에서 실행합니다.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
python -m pytest -q
handoff run --config configs/pilot_qwen35.json \
  --data tests/fixtures/synthetic.jsonl --output runs/mock \
  --backend mock --stage all
handoff summarize runs/mock --allow-synthetic
```

모의 결과는 배관 검사이며 모델 성능이 아닙니다. 실제 데이터셋으로 모의 실험하는 것은 코드에서 차단합니다. 모의 기록에는 시간이 `null`, `synthetic=true`로 저장됩니다.

## 서버에서 첫 실험

```bash
python -m pip install -e '.[gpu,dev]'
handoff doctor
python scripts/check_templates.py --models qwen35_2b qwen35_4b
handoff prepare --dataset bbh --task logical_deduction_five_objects \
  --partition pilot --limit 10 --output data/pilot_bbh.jsonl
handoff run --config configs/pilot_qwen35.json \
  --data data/pilot_bbh.jsonl --output runs/pilot_bbh --stage all
handoff summarize runs/pilot_bbh
handoff export-review runs/pilot_bbh
```

GPU 사양에 맞는 dtype·장치와 파일럿 예산은 [실행 절차](docs/server-runbook.md)에서 확인합니다. 가중치는 실행할 때 다운로드합니다. GPU가 없을 때 자동으로 CPU 실험으로 바꾸지 않습니다.

## 구현한 비교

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

`runs/<이름>/manifest.json`에 설정·모델 revision·코드 해시·문항 해시·환경을 저장합니다. `records/*.json`에는 문항별 프롬프트, 원래 생성 토큰, trace, 실제 전달 prefix, 설정, 출력, 채점, 시간이 저장됩니다. 문항 기록은 원자적으로 교체되어 중단 후 동일 명령으로 재개할 수 있습니다. 한 실행 폴더에는 동시에 한 프로세스만 접근합니다.

자료·설정·코드·실행 환경이 바뀌면 새 폴더가 필요합니다. 실패한 제공 trace를 조용히 빼지 않고 기록합니다. 데이터셋, 가중치, 실제 연구 결과, 인증 정보는 Git에 올리지 않습니다.

## 채점 범위

- AIME: `<answer>` 안의 정수만 비교합니다. `062`와 `62`는 동일합니다.
- BBH·LogiQA·ARC: 선택지 또는 과제별 짧은 문자열을 비교합니다.
- GSM8K: 숫자를 비교합니다.
- **OlympiadBench: 자료 정규화·생성은 지원하지만 공식 수학 동치 평가기 연결은 미완료입니다.** 답을 문자열만으로 맞다고 판단하지 않고 `correct=null`로 남깁니다. 이 상태의 정답률은 내보내지 않습니다.

정답률은 지정한 출력 형식에 따른 값입니다. 형식 실패율, 추론 태그 재생성률을 함께 확인해야 합니다.

## 기준 문서

[노션 실험 설계](https://app.notion.com/p/196f4466469e8284adf70106a0f596fa)의 2026-10-22 개정본에 수신 OFF/최소 설정의 구분과 현재 구현 범위를 반영했습니다. [일반 추론 데이터셋 준비](https://app.notion.com/p/401f4466469e80e5ba85f657e26776fc)에는 담당자 검토용 후보·분할·채점·이용 조건을 정리했습니다. 사용자 제공 회의록과 후속 메일을 근거로 하며, 교수님의 설명되지 않은 의도까지 확인한 것으로 간주하지 않습니다.
