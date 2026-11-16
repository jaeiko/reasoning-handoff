# 서하님 GPU 서버 실행 안내

목표는 **수신 OFF 파일럿의 정상 작동 검증**입니다. 본 평가는 파일럿 검토 후 시작합니다. 모든 명령은 저장소 루트에서 실행합니다. 최초 실행에는 모델 다운로드가 포함됩니다.

Backend.AI에서 새로 시작한다면 [스토리지·세션 설정](backend-ai.md)을 따릅니다. 현재 도우미는 네 번째 인수로 데이터셋을 지정할 수 있습니다: `bash scripts/run_pilot.sh smoke configs/pilot_qwen35_r2048.json qwen35_r2048 mmlupro`. 생략하면 아래 설명대로 LogiQA입니다. 단계별 이벤트와 `audit.json`은 [검수 안내](auditing.md)를 참고합니다. 업데이트 전 실행은 그대로 보존하고, 실행 중인 checkout에서 `git pull`하지 않습니다.

전달받은 정보는 “RTX 5090 두 대, 한 대씩 사용하는 것으로 보임”입니다. 실제 사양·배정·드라이버·여유 VRAM은 자동 점검으로 기록합니다. 기본 설정은 `cuda:0` 하나를 사용하며 오프라인은 한 모델씩, 온라인은 두 모델을 같은 GPU에 함께 적재합니다.

## 1. 저장소와 배정 GPU

비공개 저장소를 읽을 수 있는 본인 GitHub 계정 인증과 초대 수락이 필요합니다. 토큰을 코드나 URL에 넣지 않습니다.

```bash
git clone https://github.com/jaeiko/reasoning-handoff.git
cd reasoning-handoff
nvidia-smi
```

스케줄러가 배정한 환경이면 기존 `CUDA_VISIBLE_DEVICES`를 유지합니다. 직접 접속한 경우 실제 배정받은 번호 하나를 지정합니다. **물리 GPU 0을 배정받았을 때만** 다음 예시를 사용합니다.

```bash
export CUDA_VISIBLE_DEVICES=0
```

물리 GPU 1을 배정받았다면 `1`로 설정합니다. 어느 경우든 선택한 GPU는 프로세스 안에서 `cuda:0`이므로 JSON의 장치 번호는 그대로 둡니다. 두 대가 보인다는 이유로 두 대를 모두 사용하지 않습니다. 재개 시에도 같은 배정·환경 변수를 유지합니다.

## 2. 설치와 자동 점검

Python 3.11 이상, 3.12 권장. Conda 환경 `urp`에 고정 패키지를 설치합니다. 시스템 드라이버는 변경하지 않습니다.

```bash
bash scripts/server_setup.sh
```

Conda 환경 `urp`를 먼저 활성화합니다: `conda activate urp`. 환경이 활성화되지 않으면 스크립트가 오류를 표시하고 종료합니다.

설치 충돌·테스트·CUDA 연산·BF16·모델 클래스·고정 토크나이저의 ON/OFF와 추론/답 분리를 검사합니다. GPU 이름·총/여유 VRAM·compute capability·PyTorch CUDA 아키텍처·패키지·코드 커밋을 `runs/environment/`에 저장합니다. 오류가 있으면 다음 단계로 진행하지 않습니다. 사전 점검 실패 종료 코드는 2입니다.

`preflight.ready=true`는 가중치 적재 전 검사 통과이며, 실제 모델 생성 성공은 아닙니다. `weights_only_estimated_bytes`는 저장 텐서 수 × 2바이트 추정치입니다. KV 캐시·활성값·추가 작업 공간은 제외되므로 메모리 경고가 없어도 실제 실행은 OOM일 수 있습니다. RTX 5090이라는 이름만으로 실행 성공을 확정하지 않습니다.

## 3. 2문항 동작 확인

```bash
bash scripts/run_pilot.sh smoke
```

LogiQA 개발 풀의 2문항으로 Qwen3-4B와 Qwen3-8B의 단독 ON/OFF, 양방향 25/50/75/100%, SELF 50%를 실행합니다. 결과는 `runs/qwen3_4b_8b_v2_logiqa_smoke/`, 예상 기록은 **28개**입니다. 작은 정답률을 성능 결과로 주장하기 위한 실험이 아닙니다.

`summary.json`과 `records/*.json` 일부를 함께 확인합니다.

| 항목 | 확인할 필드 / 조치 |
|---|---|
| 누락 | `all_planned_records_present=true`, 예상/실제 28개 |
| 제공 추론 | solo_on의 `trace_complete_count`, `trace.status`; 미완결 원인 검토 |
| 수신 OFF | `receiver_thinking=false`, `reasoning_marker_generated_count=0`, raw_text 직접 확인 |
| 답 형식 | `answer_format_failures`, `strict_answer_only_rate`; 태그 없는 장문도 검토 |
| 길이 상한 | `generation_length_limit_count`; 상한 도달과 정상 종료 구분 |
| 절단 | `prefix.requested_ratio`, `actual_ratio`, `token_ids`; 같은 prefix로 잘린 조건 확인 |
| 채점 | 원문 답·정답·자동 채점을 수동 대조. 100% 정답은 동작 검증 요구조건이 아님 |

실패를 삭제하지 않습니다. 미완결·형식 위반이 있으면 원인을 검토하고 설정을 수정한 **새 JSON과 새 실행 이름**으로 확인합니다. 기본 v2의 제공 32,768/수신 2,048토큰도 모든 문제에 충분하다고 보장하지 않습니다. v2는 최종 출력 문법을 제한하고 단독 준비에 실패하면 전달을 시작하지 않습니다. [v2 규약](smoke-v2.md)을 확인하세요.

## 4. 개발 10문항: 단독 → 전달

```bash
bash scripts/run_pilot.sh solo
```

단독 40개를 저장합니다. 아직 실행하지 않은 전달/SELF 100개도 누락으로 표시되므로 이 단계의 `all_planned_records_present=false`는 예상된 상태입니다. 제공 trace와 OFF 출력을 확인한 뒤:

```bash
bash scripts/run_pilot.sh handoff
```

위치는 `runs/qwen3_4b_8b_v2_logiqa_offline/`, 기본 설정에서 총 **140개** 기록입니다. v2는 먼저 단독 준비 검사를 통과해야 합니다. 이전 v1 설정은 무효 제공 trace를 실패 기록으로 남기는 동작을 유지합니다. 한 모델씩 적재합니다. `summary.csv`는 비교표, `summary.json`에는 대응 통계가 있습니다. `trace_review.csv`에는 프롬프트·prefix·생성 답·원본 경로가 있으며 기존 수동 검토표를 덮어쓰지 않습니다.

## 5. 온라인 전체 시간

두 모델을 배정 GPU 한 대에 동시에 올릴 수 있을 때 별도로 실행합니다.

```bash
bash scripts/run_pilot.sh online
```

양방향 각각 제공 새 토큰 예산 256/512/1,024와 같은 두 모델 상주 상태의 수신 solo-ON/OFF를 측정합니다. 기본 10문항·seed 1개에서 총 **100개** 기록, 위치는 `runs/qwen3_4b_8b_v2_logiqa_online/`입니다. 한 방향에서 중단되면 반대 방향이 아직 계획 파일에 없을 수 있으므로 명령 종료 상태와 총 100개를 함께 확인합니다.

`online_end_to_end_seconds`는 워밍업 후 제공 생성·전달·수신 처리까지 포함합니다. 최초 다운로드/적재·파일 저장·채점은 제외됩니다. 오프라인 수신 시간으로 온라인 속도 향상을 주장하지 않습니다. `first_forward_seconds`는 순수 prefill 또는 TTFT가 아닙니다. 서로 다른 토크나이저의 토큰 수를 같은 계산 비용으로 보지 않습니다. 메모리는 해당 프로세스의 PyTorch 할당량입니다.

OOM이면 로그를 보존하고 미완료로 기록합니다. 자동 양자화·CPU offload·두 번째 GPU 사용은 하지 않습니다. 예산이나 배포 조건을 변경하면 새 설정·새 실행 폴더가 필요합니다.

## 6. 다른 개발 데이터·모델

일반 추론과 수학의 출력·채점을 모두 점검합니다.

```bash
conda activate urp
handoff prepare --dataset logiqa --partition pilot --limit 10 --output data/pilot_logiqa.jsonl
handoff prepare --dataset aime2025 --partition pilot --limit 10 --output data/pilot_aime2025.jsonl
handoff run --config configs/pilot_qwen3_4b_8b_v2.json --data data/pilot_logiqa.jsonl --output runs/qwen35_logiqa --stage all
handoff summarize runs/qwen35_logiqa
handoff run --config configs/pilot_qwen3_4b_8b_v2.json --data data/pilot_aime2025.jsonl --output runs/qwen35_aime2025 --stage all
handoff summarize runs/qwen35_aime2025
```

Gemma는 다른 실행 이름으로, 순차 적재하는 오프라인부터 시작합니다.

```bash
bash scripts/run_pilot.sh smoke configs/pilot_gemma4.json gemma4
bash scripts/run_pilot.sh solo configs/pilot_gemma4.json gemma4
bash scripts/run_pilot.sh handoff configs/pilot_gemma4.json gemma4
```

Gemma 동시 적재는 더 큰 메모리가 필요하므로 별도 점검합니다. 원래 Qwen3 후보는 `configs/pilot_qwen3.json qwen3`로 설정·이름을 함께 지정합니다. `matrix_draft.json`은 4모델·seed 3개의 확장 예시이며 처음부터 실행하지 않습니다. 개별 검증 후 체급·대표 교차 계열 쌍을 고정합니다. 위 28/140/100개는 기본 2모델·seed 1개에서만 적용됩니다.

## 7. 중단·재개·전달

- tmux 또는 서버 작업 스케줄러로 접속 종료에 대비합니다.
- `runs/<실행>/logs/`에 출력·오류를 누적 저장합니다. `model_loading`은 적재 시작, `case_saved`는 문항 저장 완료입니다.
- 같은 코드·설정·문항·패키지·GPU 배정으로 같은 명령을 다시 실행하면 완료 기록을 건너뜁니다. 전체 완료 단계는 모델도 다시 적재하지 않습니다.
- 실행 도중 `git pull`하지 않습니다. 코드·패키지·GPU 배정/환경 변수를 바꿨다면 새 폴더를 사용합니다.
- 새 설정 예시: `bash scripts/run_pilot.sh smoke configs/pilot_custom.json qwen3_4b_8b_custom`.
- 오류 메시지를 보존합니다. 설정을 바꾼 뒤 이전 결과와 합치거나 기록을 수동 편집해 해시 검사를 우회하지 않습니다.

팀에 전달할 묶음: `manifest.json`, `plan.json`, `environment/`, `records/`, `logs/`, `summary.json`, `summary.csv`, `trace_review.csv`, 데이터와 `.meta.json`, 설정 JSON. 공통 `runs/environment/`의 설치·점검 로그와 다른 작업과의 GPU 경쟁 여부 메모도 포함합니다. 데이터·원본 trace는 Git에서 제외되므로 팀의 별도 보관 위치로 전달합니다.

## 8. 본 평가 전

개발 파일럿에서 추론 종료·OFF 출력·채점·메모리·시간 측정을 확인하고 모델·예산·샘플링·seed·표본·주 비교를 고정합니다. 그다음 LogiQA test·ZebraLogic·MMLU-Pro·AIME2026 등을 사용합니다. 정답률을 보고 유리한 문항만 남기지 않습니다.

현재는 수신 OFF 구현입니다. 공식 minimum·자유 이어쓰기는 미구현입니다. OlympiadBench도 공식 동치 채점 통합 전이므로 `correct=null`이며 정답률 본 평가에 사용하지 않습니다. AIME2025와 LogiQA/ZebraLogic/MMLU-Pro 개발 파일럿은 이 기능 없이 시작할 수 있습니다.
