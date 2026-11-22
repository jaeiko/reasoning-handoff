# MMLU-Pro 4B→8B 중간 근거 파일럿

Qwen3-4B의 풀이 입력 끝에 `<evidence>`를 먼저 열고, 문제 풀이에 필요한 구체적인 사실이나 관계를 한두 문장으로 적으라고 요청한다. 512토큰 이내에 `</evidence>`가 생성되면 그 토큰에서 멈춘다. 블록 안에서 실제로 생성된 원문만 8B에 전달한다. 전달문은 4B 토크나이저 기준 최대 64토큰이다. 8B는 풀이 블록이 닫힌 상태에서 객관식 답을 낸다. 근거 블록을 완성하지 못한 문항은 실제 쓴 비용과 함께 실패로 기록한다. 모델이 열기 표시까지 직접 쓰도록 한 첫 방식은 `experiment/mmlupro-evidence-stop`에 보존한다.

같은 문항에서 8B에 최대 512토큰 풀이 예산을 주고 혼자 풀게 한 조건과, 같은 4B 지시문으로 최대 512토큰까지 생성한 뒤 앞부분 전체를 8B에 넘긴 조건도 실행한다. 8B는 두 이식 조건에서 같은 즉답 프롬프트를 받는다. 각 문항에서 세 조건의 실행 순서를 고정된 시드로 섞는다. 고정 길이 대비 효과에는 한 줄 근거만 보내는 효과와 송신을 일찍 멈추는 효과가 함께 들어 있다.

## 실행

여유 GPU를 할당한 실험 환경에서 [CUDA 프로필](environment-profiles.md)에 맞춰 패키지를 설치한다. 기본 설정은 4B와 8B를 서로 다른 GPU에 적재한다. 두 모델과 각 실행의 임시 메모리를 한 카드에 올릴 공간이 있으면, 설정 사본의 `devices`를 둘 다 `cuda:0`으로 지정할 수 있다. 모든 조건을 같은 장비에서 실행하고 `environment/`의 메타데이터를 보존한다. 준비와 실행은 이 브랜치의 같은 체크아웃에서 한다.

```bash
export PYTHONPATH="$PWD/src"
mkdir -p runs/inputs
python -m handoff.cli prepare --dataset mmlupro --partition pilot \
  --seed 20261022 --limit 70 --output runs/inputs/mmlupro-validation-70.jsonl

run_dir="runs/mmlupro-evidence-$(date -u +%Y%m%dT%H%M%SZ)"
python -m handoff.evidence_review prepare runs/inputs/mmlupro-validation-70.jsonl \
  configs/pilot_mmlupro_evidence.json "$run_dir" --sample-size 8
flock -n runs/.controlled-pilot.lock python -m handoff.controlled run "$run_dir"
python -m handoff.controlled audit "$run_dir"
python -m handoff.evidence_review review-template "$run_dir" "$run_dir/review.jsonl"
```

기존 MMLU-Pro 70문항의 정규화된 JSONL이 있으면 첫 준비 명령을 생략하고 그 파일을 사용한다. 원본 70문항의 내용과 순서는 해시로 확인한다. 다른 실험과 같은 GPU를 공유할 때는 서버에서 쓰는 공용 GPU 잠금 경로를 지정한다. 장비 확인에 실패하거나 다른 GPU 작업이 감지되면 실행을 멈춘다.

## 실제 전달문 검토

- `exposed`로 표시하는 경우는 전달문이 정답 보기를 명시하거나 그 보기를 의미상 그대로 제시하거나 다른 보기를 모두 제거한 경우다.
- `clean`은 위 조건에 해당하지 않는다. 문제에 적용할 규칙, 계산의 일부, 확인할 중간 관계가 여기에 해당할 수 있다. 근거가 모호하거나 부정확해도 정답 노출과는 별개다.
- `uncertain`은 원문을 읽어도 정답과 사실상 같은 정보인지 판단하기 어려운 경우다.

`review.jsonl`에서 `decision`과 이유를 채운 다음 `python -m handoff.evidence_review summarize "$run_dir" "$run_dir/review.jsonl"`을 실행한다. 어느 이식 조건에서든 정답이 드러난 문항 ID를 세 조건 모두에서 제외한다. 불확실한 문항도 함께 제외한 결과를 별도로 확인할 수 있다. 토큰은 실제 요청의 입력과 출력을 모두 합산한다. 시간은 모델 적재를 제외한 문항 처리 시간과 모델 요청 시간의 합계를 기록한다. 이번 표본의 목적은 중단·전달·채점과 비용 계산 검증이다.
