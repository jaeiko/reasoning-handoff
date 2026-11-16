# Qwen3 4B·8B MMLU-Pro 온라인 파일럿

validation 선정 seed 20261022의 앞 2문항에서 장비와 측정 경로를 시험합니다. 이어서 앞 10문항 전체를 새 실행으로 측정할 계획입니다. 생성 seed는 17입니다. 설정 파일의 BF16, 모델 revision, ON/OFF 샘플링, `finite` 답변 정책을 사용합니다.

## 모델 상주 메모리

Backend.AI 터미널에서 실행합니다. 아래 경로는 A5000 세션의 기존 저장소, CUDA 12.8 환경, Hugging Face 캐시를 사용합니다.

```bash
repo=/home/work/urp-trade-off/reasoning-handoff
cd "$repo"
git fetch origin
rev="$(git rev-parse origin/main)"
checkout="${repo%/*}/reasoning-handoff-qwen3-${rev:0:12}"
if [[ ! -e "$checkout" ]]; then
  git worktree add --detach "$checkout" "$rev"
fi
export HANDOFF_VENV="$repo/.venv-cu128"
export HF_HOME="/home/work/urp-trade-off/hf-cache"
export PYTHONPATH="$checkout/src"
profile="$(PATH="$HANDOFF_VENV/bin:$PATH" bash "$checkout/scripts/detect_gpu_profile.sh")"
probe="$repo/runs/environment/mmlupro_pair_residency_$(date -u +%Y%m%dT%H%M%SZ).json"
"$HANDOFF_VENV/bin/python" -m handoff.cli preflight \
  --config "$checkout/configs/pilot_qwen3_4b_8b_v2.json" \
  --provider qwen3_4b --receiver qwen3_8b --dependency-profile "$profile" \
  --verify-residency --output "$probe"
printf '%s\n' "$probe"
```

`residency.after_load`에서 두 모델 적재 직후의 GPU 여유·할당·예약 바이트를 보고, `residency.warmups`에서 두 모델을 함께 올려 둔 상태에서 각각 수행한 짧은 워밍업을 확인합니다. `residency.models`의 모델별 `load_seconds`는 최초 모델 적재 시간입니다. 적재나 워밍업에서 OOM이 나면 `ready=false`와 오류를 확인합니다.

고정된 Qwen3 두 모델의 BF16 가중치 추정치는 약 22.75 GiB입니다. 두 모델 설정 모두 길이 32,768의 BF16 KV 캐시 하나에 약 4.5 GiB가 필요합니다. 이 계산에는 프롬프트 길이와 생성 중 임시 메모리가 빠져 있으므로, 짧은 워밍업이 성공하더라도 긴 단독 ON 요청의 여유를 따로 판단합니다. A5000 24GB에서 여유가 부족하면 32GB급 카드 한 장에 같은 두 모델을 올려 같은 문항·설정으로 검증을 이어갑니다. 연구실 cu130 환경에서는 기존 가상환경 경로를 `HANDOFF_VENV`에 넣고 해당 장비의 저장소·캐시 경로를 사용합니다. [Qwen3-4B 설정](https://huggingface.co/Qwen/Qwen3-4B/blob/1cfa9a7208912126459214e8b04321603b3df60c/config.json), [Qwen3-8B 설정](https://huggingface.co/Qwen/Qwen3-8B/blob/b968826d9c46dd6066d109eabc6255188de91218/config.json)

## 온라인 실행

상주 점검과 구성된 출력 예산의 메모리 여유를 확인한 같은 장비에서 실행합니다. Backend.AI에서는 위와 같은 `/home/work/urp-trade-off/reasoning-handoff`가 실행 위치입니다.

```bash
cd "$repo"
bash <(git show "${rev}:scripts/launch_qwen3_pilot.sh") "" "$rev" 2 online
# 2문항 검증 후 고정된 첫 10문항을 측정할 때 2를 10으로 바꿉니다.
```

실행기가 출력하는 `Results:`의 전체 경로는 `/home/work/urp-trade-off/reasoning-handoff/runs/mmlupro_qwen3_4b_8b_v2_online_pilot2_<UTC>` 형태입니다. `Watch:` 뒤에 출력된 명령을 터미널에서 실행하면 진행을 자동 확인할 수 있습니다.

- 문항당 4B와 8B의 단독 ON/OFF 4건과 양방향 전달 6건을 계획합니다. 제공 모델은 256·512·1,024 새 토큰에서 각각 중단하며, 그 전에 풀이를 닫으면 그 시점에서 멈춥니다. 수신 모델은 OFF입니다. 첫 2문항은 20건, 첫 10문항은 100건입니다.
- 양방향 계획을 한 번에 저장한 뒤 두 모델을 한 프로세스에 적재하고, 각각 고정 입력으로 1회 워밍업합니다. 각 방향에서 같은 문항에 대한 세 예산과 수신 단독 ON/OFF 순서를 seed로 섞습니다.
- `online_end_to_end_seconds`는 요청 시작부터 답변 출력 디코딩 완료까지입니다. 전달 건의 `online_timing`에는 제공 요청, 원문 분리·전달문 조립, 수신 요청 시간이 남습니다. 제공·수신 요청 시간에는 각각 토큰화·입력 처리·생성·출력 디코딩이 포함됩니다. 적재와 워밍업, 파일 저장, 채점은 시간 구간 밖에 있습니다. `generation_seconds`는 토큰화 뒤 모델의 생성 경로를 재므로 요청 경과시간과 다른 열입니다.
- 제공자의 `donor_trace_status=partial`과 `donor_generation.finish_reason=length`가 함께 있으면 의도한 온라인 예산 중단입니다. 그 전에 끝난 미완결과 비어 있거나 사용 불가능한 제공 출력은 분리해 확인합니다. 오프라인 단독 ON의 상한 미완결, 수신 상한, 형식 실패, 정상 오답도 각각 집계합니다.
- 생성에 사용된 토큰과 요청 경과시간을 비용 대리 지표로 보고합니다. GPU 요금, 에너지, FLOPs의 절감 여부는 각각 실측이 있어야 판단할 수 있습니다. 다른 장비의 LogiQA 시간은 별도 결과로 읽습니다.

`Results:`의 경로를 아래에서 `RUN`이라고 합니다. 파일 브라우저의 `reasoning-handoff/runs/`에서 실행 ZIP과 진행 상태를 내려받을 수 있습니다.

- `$RUN/plan.json`, `$RUN/records/`, `$RUN/audit.json`에 계획·원문·검수가 있습니다.
- `$RUN/summary.csv`, `$RUN/trace_review.csv`, `$RUN/environment/online-memory-bidirectional.json`에 요약·전달문·동시 상주 측정이 있습니다. 최초 적재 시간은 `$RUN/environment/qwen3_4b.json`과 `$RUN/environment/qwen3_8b.json`에 있습니다.
- `$RUN.launch.log`는 실행 로그이고, 완료 이후 `$RUN.zip`을 받을 수 있습니다. `$RUN.progress.json`과 `$RUN.progress.txt`는 감시를 실행했을 때 생깁니다.

## 견고성 검증

파일럿의 전달문 판정에서 정답 결론이 들어간 건을 식별합니다. 전체 수치와 함께 정답 노출을 제외한 문항에서 동일 문항 단독 기준선을 다시 계산합니다. 제공 모델이 낸 최종 답만 전달하는 진단에서는 제공자의 정답과 오답을 모두 그대로 사용하고, 전체 풀이를 만들어 그 답을 얻는 시간도 포함합니다. 답을 탐지하거나 생성을 중단하는 규칙은 공식 정답을 참조하지 않고 validation에서 정한 뒤 최종 평가 전에 고정할 계획입니다.

수신자의 짧은 검산이나 구조화된 힌트를 시험하는 경우 별도 조건으로 실행하고 추가 처리 시간을 계측합니다. 수신 OFF와 `finite`는 템플릿 및 답변 출력 제약입니다. 수신 프롬프트의 입력 처리와 답변 생성은 수행됩니다.
