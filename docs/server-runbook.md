# 서하님 서버 실행 절차

실행 목표는 첫 GPU 파일럿이며 아직 본 실험 설정이 확정된 상태는 아닙니다. CUDA GPU 사양·메모리·드라이버는 현재 미확인입니다. 모든 명령은 저장소 루트에서 실행합니다.

## 1. 저장소와 환경

```bash
git clone https://github.com/jaeiko/reasoning-handoff.git
cd reasoning-handoff
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e '.[gpu,dev]'
mkdir -p runs/environment
handoff doctor > runs/environment/doctor.json
python -m pip freeze > runs/environment/pip-freeze.txt
git rev-parse HEAD > runs/environment/git-commit.txt
python -m pytest -q
```

private 저장소를 읽을 수 있는 본인 GitHub 인증이 필요합니다. 인증 토큰을 코드나 설정 파일에 넣지 않습니다. 설치가 CUDA 드라이버와 맞지 않으면 오류 출력·doctor 결과를 먼저 보존하고 환경을 조정합니다. PyTorch 버전을 바꾼 실험은 별도 결과 폴더에 저장합니다. 실제로 동작하는 환경이 확인되기 전에는 GPU 성공이라고 기록하지 않습니다.

## 2. 모델 형식 검사

```bash
python scripts/check_templates.py --models qwen35_2b qwen35_4b
```

이 명령은 가중치를 받지 않고 토크나이저만 검사합니다. 실제 생성 검증은 다음 단계입니다. 처음 시작할 때 최신 후보 사용이 어려우면 `configs/pilot_qwen3.json`으로 원래 노션 쌍을 검사할 수 있습니다. 서로 다른 후보의 결과는 섞지 않습니다.

## 3. 개발 문항 고정

```bash
handoff prepare --dataset bbh --task logical_deduction_five_objects \
  --partition pilot --limit 10 --output data/pilot_bbh.jsonl
handoff prepare --dataset logiqa --partition pilot --limit 10 \
  --output data/pilot_logiqa.jsonl
handoff prepare --dataset aime2025 --partition pilot --limit 10 \
  --output data/pilot_aime2025.jsonl
```

기존 문항 파일은 덮어쓰지 않습니다. `.meta.json`을 함께 보관합니다. AIME2026와 OlympiadBench는 파일럿으로 받는 명령을 차단했습니다. 먼저 개발 자료로 코드를 확인합니다.

## 4. 첫 단독 실행과 OFF 점검

```bash
handoff run --config configs/pilot_qwen35.json --data data/pilot_bbh.jsonl \
  --output runs/pilot_bbh --stage solo
handoff summarize runs/pilot_bbh
```

`records/*.json`에서 다음을 확인합니다.

- `solo_on`: `trace.status=complete`인 비율, 출력 제한 `finish_reason=length` 비율.
- `solo_off`: `receiver_thinking=false`, `reasoning_marker_generated=false`, `<answer>` 밖 추가 텍스트 여부.
- 동일 모델의 생성 길이·시간과 최대 메모리.
- 설정에서 OFF로 되어 있어도 실제 출력이 위반하면 그대로 남기고 본 실험으로 확대하지 않습니다.

파일럿 생성은 짧은 문제에서도 시간이 걸릴 수 있습니다. 초기 `provider_max_new_tokens=8192`는 어려운 수학에 충분하다고 검증한 값이 아닙니다. 종료율을 확인한 후 설정을 새 파일로 고정하고 새 실행 폴더에서 다시 검사합니다. 정답을 보고 유리한 개별 문항만 남기지 않습니다.

## 5. 양방향과 SELF

```bash
handoff run --config configs/pilot_qwen35.json --data data/pilot_bbh.jsonl \
  --output runs/pilot_bbh --stage handoff
handoff summarize runs/pilot_bbh
handoff export-review runs/pilot_bbh
```

오프라인은 한 모델씩 적재합니다. donor 기록과 실제 prefix를 재사용하므로 두 모델을 동시에 올릴 필요는 없습니다. 조건별 누락 여부, 무효 제공 trace, 실제 절단 비율, 추가 추론 출력, 표면적 정답 노출 신호를 확인합니다. 기존 실행이 중단되면 같은 명령을 다시 실행합니다. 이미 완료된 문항은 다시 생성하지 않습니다.

## 6. 온라인 전체 시간

두 모델이 함께 GPU에 올라갈 메모리가 있을 때 실행합니다. 부족하면 이 실험 조건은 수행하지 못한 것으로 기록합니다. 코드가 몰래 CPU offload로 바꾸지는 않습니다. 2개 GPU를 쓰려면 설정의 `devices`를 각각 `cuda:0`, `cuda:1`로 바꾸고 새 폴더에서 시작합니다.

```bash
handoff run --config configs/pilot_qwen35.json --data data/pilot_bbh.jsonl \
  --output runs/online_bbh --stage online --provider qwen35_2b --receiver qwen35_4b
handoff run --config configs/pilot_qwen35.json --data data/pilot_bbh.jsonl \
  --output runs/online_bbh --stage online --provider qwen35_4b --receiver qwen35_2b
handoff summarize runs/online_bbh
```

두 모델 초기 적재 시간은 별도로 저장합니다. 문항별 `online_end_to_end_seconds`가 상주 조건의 전체 지연 시간입니다. OFF/ON 단독 기준선도 같은 적재 조건에서 자동으로 측정합니다. 오프라인 수신 시간과 온라인 전체 시간을 같은 열로 비교하지 않습니다.

## 7. 기록과 전달

실험별로 `manifest.json`, `environment/`, `records/`, `summary.json`, `summary.csv`, 수동 검토표를 한 묶음으로 보관합니다. Git에는 코드·설정·문서만 올리는 것이 기본입니다. 대량 원본 trace와 데이터셋은 현재 `.gitignore`에서 제외됩니다. 서버의 보관 경로와 팀 전달 방법은 팀에서 정한 위치를 사용합니다.

수동 검토표에 같은 정답 숫자가 있다는 것만으로 ‘정답 누출’이라고 표시하지 않습니다. 해당 prefix를 읽고 최종 답을 명시했는지 확인합니다. 제공 모델의 최종 오답만 보고 prefix에 오류가 있었다고 판단하지 않습니다.

## 8. 멈춰야 하는 오류와 재개

메모리 부족·템플릿 변경·컨텍스트 초과·모델 다운로드 실패는 오류로 종료됩니다. 완료된 문항은 유지됩니다. 설정이나 코드를 바꾸면 기존 폴더 재개를 거부하므로 새 폴더를 지정합니다. `records`를 수동 편집하여 설정 불일치를 숨기지 않습니다. 수동 라벨은 별도 검토표에 기록합니다.

실험 코드의 출력 형식과 단독 기준선부터 검증한 후 범위를 넓히는 순서를 유지합니다. 일반 추론 후보 조사 담당인 보영님·채선님에게는 `docs/datasets.md`의 비교 기준을 공유할 수 있습니다. 이 저장소 구현 작업에서 팀원에게 직접 메시지를 보내지는 않았습니다.
