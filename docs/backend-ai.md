Sirius / Backend.AI에서 일반 GPU 실행하기

사용자 화면의 `urp-trade-off`가 `READY`, 사용 방식 `general`, 읽기 및 쓰기라면 작업용 스토리지 폴더 생성 단계는 완료된 것이다. `sp1:nfs`는 저장소 위치다. `최대 크기 ∞`나 가용량 설정 미지원 표시는 물리 디스크가 무한하거나 GPU가 준비됐다는 뜻이 아니다.

사용자 확인 사례에서는 교외에서 학교 VPN을 연결해야 `siriuscluster.skku.edu:10200`의 앱 프록시에 접속할 수 있었다. VPN 연결 전에는 세션이 RUNNING이어도 Terminal/JupyterLab이 `커널을 소켓 큐에 추가합니다...`에서 멈췄다. Mac에서 Whale의 붙여넣기가 동작하지 않았지만 Chrome에서는 동작했다. Chrome의 터미널에 포커스를 둔 뒤 `Command+V`를 사용한다. `set -g mouse off`는 Bash 명령이 아니며 붙여넣기를 위해 반드시 실행할 필요는 없다. tmux에서 드래그 선택이 풀릴 때 Bash에서 `tmux set -g mouse off`를 실행한 뒤 드래그하고 `Command+C`로 복사한다. 웹터미널이 마우스를 계속 가로채면 Shift를 누른 채 드래그하는 방법도 시도한다. `Control+C`는 실행 중인 명령을 중단하므로 복사 단축키와 구분한다.

**스토리지에서 GPU 세션으로**

1. 시작 → Interactive 세션 생성 또는 세션 → 새 세션으로 이동한다.
2. Python 3.12 및 사용할 PyTorch/CUDA와 호환되는 Linux 이미지를 고른다. 가능하면 서하의 PyTorch `2.14.1+cu130`과 맞춘다. 사이트의 실제 이미지 목록은 관리 설정에 따라 다르다.
3. 단일 노드, GPU 한 장으로 시작한다. BF16 지원 GPU를 선택하고, 물리 GPU 종류·총 VRAM·분할/MIG 여부를 확인한다. `FGPU 0.00/2.00`은 사용량/한도 표시이며 GPU 모델이나 VRAM을 알려주지 않는다.
4. 오프라인 4B/8B는 한 번에 한 모델씩 올리므로 32GB급이 시작점이다. 온라인은 두 모델이 같은 GPU에 상주하므로 48GB 이상이면 여유가 있다. 24GB도 오프라인을 시도할 수 있으나 긴 입력/출력의 성공을 보장하지 않는다. 두 장을 배정받아도 현재 기본 설정이 VRAM을 자동 합치지는 않는다.
5. 초기 자원은 CPU 4–8코어, RAM 32GB 정도로 시작하고 quota와 실제 사용량에 따라 조정한다. 화면의 RAM 한도가 50GiB라면 64GB를 요청할 수 있다고 가정하지 않는다. 대기열과 다른 사용자의 배정은 별도로 확인한다.
6. 스토리지 연결 단계에서 **`urp-trade-off`를 읽기 및 쓰기로 선택**한다. 마운트 경로는 화면이 표시한 값을 사용한다. 아래 예시는 `/home/work/urp-trade-off`다. 스토리지 상세 창의 Quota Scope/VFolder 내부 ID 경로를 터미널 경로로 쓰지 않는다.
7. 세션이 RUNNING이 되면 Terminal 앱을 연다. 단순히 스토리지만 생성한 상태에서는 GPU를 쓸 수 없다.

사용자에게 표시된 `PyTorch (NGC) 25.03 / x86_64 / PyTorch 2.7 / Python 3.12 / GPU:CUDA12.8` 이미지는 기본 실행 환경으로 선택할 수 있다. 이는 저장소의 고정 의존성이 이미 설치됐다는 뜻이 아니다. `default` 그룹과 `cuda02-medium`의 CPU 8코어, RAM 40GiB, SHM 1GiB, FGPU 1.0, 세션 1, 단일 노드/컨테이너 1을 시작값으로 유지한다. OpenMP 자동 최적화는 기본 ON을 유지한다. CPU·RAM·FGPU·세션 수를 모두 최대로 늘릴 필요는 없다. MEM은 시스템 RAM이며 GPU VRAM이 아니다. FGPU 2.0으로 올려도 기본 코드가 두 장의 VRAM을 자동 합치지는 않는다.

CUDA 12.8 표시는 이미지의 기본 CUDA이지 호스트 드라이버의 지원 상한이 아니다. 세션을 시작한 뒤 **설치 전에** 확인한다.

```bash
nvidia-smi
python - <<'PY'
import torch
print('Image PyTorch:', torch.__version__, 'image CUDA:', torch.version.cuda)
print('CUDA available:', torch.cuda.is_available())
if torch.cuda.is_available():
    print('GPU:', torch.cuda.get_device_name(0))
    print('VRAM GiB:', torch.cuda.get_device_properties(0).total_memory / 2**30)
PY
```

드라이버가 CUDA 13.0을 지원하면 이미지가 CUDA 12.8이어도 별도 venv에서 아래 cu130 wheel을 설치·검증하는 경로를 사용할 수 있다. 공식 wheel 확인 당시 cu130에는 `2.14.1+cu130`이 있었고 cu128에는 같은 버전이 없었다. 따라서 존재를 확인하지 않고 `torch==2.14.1+cu128`을 안내하거나 이미지의 PyTorch 2.7을 그대로 사용하지 않는다.

**확인된 A5000 / CUDA 12.8 경로**

사용자 세션은 RTX A5000 24GB, NVIDIA 드라이버 570.169, CUDA 지원 상한 12.8, Python 3.12.3, BF16 지원이었다. 이 서버에는 `gpu-cu128` extra를 선택한다. 이 프로필은 PyTorch 2.11.0, Transformers 5.20.2, Accelerate 1.15.0, Datasets 5.1.0을 고정한다. 서하 서버의 기존 `gpu` extra와 모델/생성 설정은 바꾸지 않는다. 드라이버를 바꾸거나 cu130을 강제로 설치하지 않는다.

아직 실험을 실행하지 않은 checkout에서 아래를 순서대로 진행한다. 각 명령이 실패하면 다음 단계로 넘어가지 않고 해당 오류를 확인한다.

```bash
cd /home/work/urp-trade-off/reasoning-handoff
git status --short
git pull --ff-only
python3 -m venv .venv-cu128
source .venv-cu128/bin/activate
export HF_HOME=/home/work/urp-trade-off/hf-cache
export PIP_CACHE_DIR=/home/work/urp-trade-off/pip-cache
export PYTHONUNBUFFERED=1
bash scripts/install_cu128.sh
```

NGC 25.03은 pip 제약을 venv에도 상속시킬 수 있다. 사용자 서버에서는 설치 요구 `torch==2.11.0+cu128`과 이미지의 제약 `torch==2.7.0a0+7c8ec84dab.nv25.3`이 충돌했다. 설치 스크립트는 자기 프로세스와 자식 프로세스에서만 `PIP_CONSTRAINT=/dev/null`, `PIP_BUILD_CONSTRAINT=/dev/null`을 지정한다. 이미지의 제약 파일은 변경하지 않는다. 저장소의 고정 버전·의존성 해석·pip check·TLS/패키지 검증은 유지한다. 설치 단계가 실패하면 즉시 종료하고 이후 단계를 성공으로 표시하지 않는다. 로그는 `runs/environment/install-cu128-<UTC시각>.log`에 저장된다.

기존 명령에서 두 pip 설치가 실패한 뒤 `pip check`가 `No broken requirements found`를 출력해도 설치 성공이 아니다. 설치된 패키지만 검사한 결과이며, 바로 뒤의 `No module named pytest`도 개발 의존성이 설치되지 않았음을 보여준다. 현재 venv를 삭제하거나 이미지의 torch 제약 파일을 지울 필요 없이 위 스크립트로 다시 설치할 수 있다.

수동으로 설치해야 한다면 두 설치 명령 각각에 프로세스 범위의 빈 제약을 지정한다.

```bash
PIP_CONSTRAINT=/dev/null PIP_BUILD_CONSTRAINT=/dev/null python -m pip install 'torch==2.11.0+cu128' --index-url https://download.pytorch.org/whl/cu128
PIP_CONSTRAINT=/dev/null PIP_BUILD_CONSTRAINT=/dev/null python -m pip install -e '.[gpu-cu128,dev]'
```

스크립트 종료 후 현재 터미널에서도 `source .venv-cu128/bin/activate`를 실행한다. 부모 셸의 활성화 상태는 자식 스크립트가 바꿀 수 없다. 복사가 어려우면 파일브라우저에서 `reasoning-handoff/runs/environment/`의 로그 파일을 열거나 내려받는다.

설치 후 다음 CUDA 연산을 확인한다.

```bash
python - <<'PY'
import torch
print('PyTorch:', torch.__version__, 'CUDA:', torch.version.cuda)
assert torch.__version__.startswith('2.11.0') and torch.version.cuda == '12.8'
assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
x = torch.randn((1024, 1024), device='cuda:0', dtype=torch.bfloat16)
y = x @ x
torch.cuda.synchronize()
assert torch.isfinite(y).all().item()
print('CUDA BF16 matmul passed:', torch.cuda.get_device_name(0))
PY
```

실제 모델 실행 전에는 다음 순서로 진행한다.

```bash
cfg=configs/pilot_qwen3_4b_8b_v2.json
python -m handoff.cli prepare --dataset mmlupro --partition pilot --limit 2 --seed 20261022 --output data/mmlupro_a5000_smoke2.jsonl
python -m handoff.cli preflight --config "$cfg" --dependency-profile gpu-cu128 --output runs/environment/preflight-cu128.json
python -m handoff.cli run --config "$cfg" --data data/mmlupro_a5000_smoke2.jsonl --output runs/mmlupro_a5000_smoke2 --backend transformers --stage solo
python -m handoff.cli audit runs/mmlupro_a5000_smoke2 --allow-incomplete
python -m handoff.cli summarize runs/mmlupro_a5000_smoke2
```

solo 단계는 2문항 × 2모델 × ON/OFF = 8개 기록이며 handoff 20개는 아직 미실행이다. 이 시점에 `all_planned_records_present=false`는 예상된 상태다. 원문·형식·추론 종료·OFF 준수·메모리 사용을 검토한 뒤 **같은 자료/config/환경과 출력 폴더**에서 `--stage handoff`를 실행하고 엄격한 audit를 한다.

```bash
python -m handoff.cli run --config "$cfg" --data data/mmlupro_a5000_smoke2.jsonl --output runs/mmlupro_a5000_smoke2 --backend transformers --stage handoff
python -m handoff.cli audit runs/mmlupro_a5000_smoke2
python -m handoff.cli summarize runs/mmlupro_a5000_smoke2
python -m handoff.cli export-review runs/mmlupro_a5000_smoke2
```

24GB에서는 우선 오프라인만 검증한다. 기본 온라인은 두 모델을 같은 GPU에 함께 적재하므로 자동으로 이어 실행하지 않는다. 8B가 CPU로 자동 offload되거나 양자화되는 설정은 아니다.

두 PyTorch 버전에서 작은 무작위 모델의 CPU 생성 API와 회귀 검사를 수행하는 CI를 추가했다. CPU 검사 통과는 A5000 CUDA 생성 성공을 뜻하지 않는다. 실제 가중치·토크나이저·데이터 다운로드와 GPU 생성은 위 서버 단계에서 확인한다. 두 환경의 절대 실행 시간을 직접 합쳐 비교하지 말고, 각 환경의 패키지·GPU·데이터 manifest를 보존한다. 아래 최초 설치의 cu130 명령은 CUDA 13 지원 서버용이며 이 A5000 절차와 섞지 않는다.

두 프로필의 PyTorch 버전도 다르므로 같은 개발 문항 일부를 겹쳐 종료/형식/채점을 대조한다. 동일 seed가 동일 생성 토큰을 보장하지 않는다. 각 데이터셋의 모든 기준선과 전달 조건은 같은 환경에서 완결하고, 본 평가의 공통 소프트웨어 조건은 팀에서 확정한다.

**가져오기 & 실행 메뉴를 사용할 때**

`GitHub 저장소 가져오기`는 저장소를 별도 스토리지 폴더로 가져온 뒤 세션에 연결하는 편의 기능이다. URL에는 `https://github.com/jaeiko/reasoning-handoff`를 쓰며, 가져온 폴더가 생기면 세션에 그것을 마운트하고 실제 branch/commit을 확인한다. 비공개 저장소는 사이트가 지원하는 계정 인증과 권한이 필요하다. 비밀 토큰을 URL에 붙이지 않는다.

이미 만든 `urp-trade-off` 안에 코드와 cache/결과를 모으려면 **이 폴더만 마운트한 뒤 터미널에서 clone하는 아래 경로**가 간단하다. 두 경로를 중복으로 진행할 필요는 없다. `노트북 가져오기`와 Colab 노트북은 일반 GPU CLI 실행에 필요하지 않다. 두 스토리지를 쓰더라도 코드 위치와 cache/결과 위치를 명확히 분리하고 모두 연결한다.

**최초 설치**

아래 명령은 대상 GPU 서버에서 실행한다. 현재 Codex CPU 검증이 Sirius의 설치·GPU 생성 성공을 뜻하지는 않는다. 기존 checkout이 있다면 clone을 반복하거나 작업을 덮어쓰지 않고 위치와 상태부터 확인한다.

```bash
# 실제 마운트 위치로 바꾼다. 각 명령이 성공했는지 확인하며 진행한다.
project_storage=/home/work/urp-trade-off
test -d "$project_storage"
cd "$project_storage"
df -h .
nvidia-smi
python3 --version

git clone --branch main --single-branch https://github.com/jaeiko/reasoning-handoff.git
cd reasoning-handoff
git rev-parse HEAD
python3 -m venv .venv
source .venv/bin/activate
export HF_HOME="$project_storage/hf-cache"
export PIP_CACHE_DIR="$project_storage/pip-cache"
export PYTHONUNBUFFERED=1

# 호스트 드라이버가 CUDA 13.0 wheel을 지원할 때:
python -m pip install 'torch==2.14.1+cu130' --index-url https://download.pytorch.org/whl/cu130
python -m pip install -e '.[gpu,dev]'
python -m pip check
python -m pytest -q -ra
ruff check src tests scripts
```

Python 3.11 이상이 필수이고 3.12를 권장한다. 드라이버가 CUDA 13.0을 지원하지 않으면 관리자에게 지원 이미지/런타임을 확인하고 팀에서 CUDA build까지 맞춘다. 컨테이너에서 호스트 드라이버를 교체하지 않는다. `nvcc`가 없어도 CUDA용 PyTorch runtime으로 실행할 수 있지만, 실제 GPU 연산은 아래에서 검증해야 한다. 시스템/이미지에 CPU용 torch가 있더라도 이번 venv에는 CUDA build를 명시적으로 설치한다.

Sirius의 Git 인증은 Codex 인증을 자동 공유하지 않는다. 비공개 clone에 실패하면 본인 계정에 허가된 사이트의 인증 수단을 사용한다. 패키지·모델 다운로드 실패는 실제 오류와 사이트의 outbound 정책을 확인한다. GitHub, raw.githubusercontent.com, PyPI, PyTorch wheel 저장소, Hugging Face 및 다운로드 리디렉션 목적지에 접근할 수 있어야 한다.

**CUDA 작동과 환경 기록**

Backend.AI가 지정한 `CUDA_VISIBLE_DEVICES`는 유지한다. 배정 장치가 프로세스 안에서 `cuda:0`이면 config의 기본 장치도 그대로 쓴다. 서하 서버의 사진상 GPU 0/1 번호를 여기에 복사하지 않는다.

```bash
python - <<'PY'
import torch
print('PyTorch:', torch.__version__, 'CUDA:', torch.version.cuda)
assert torch.cuda.is_available(), 'CUDA unavailable'
print('GPU:', torch.cuda.get_device_name(0))
assert torch.cuda.is_bf16_supported(), 'BF16 unavailable'
x = torch.randn((1024, 1024), device='cuda:0', dtype=torch.bfloat16)
y = x @ x
torch.cuda.synchronize()
assert torch.isfinite(y).all().item()
print('CUDA BF16 matmul passed')
PY

mkdir -p runs/environment
stamp="$(date -u +%Y%m%dT%H%M%SZ)"
python -m handoff.cli doctor > "runs/environment/doctor-${stamp}.json"
python -m pip freeze > "runs/environment/pip-freeze-${stamp}.txt"
nvidia-smi -q > "runs/environment/nvidia-smi-${stamp}.txt"
git rev-parse HEAD > "runs/environment/git-commit-${stamp}.txt"
```

서하와 같은 GPU일 필요는 없지만 정확도 비교에 사용하는 코드/문항/설정은 맞춘다. 시간은 같은 GPU·전력 제한·공유 부하 조건의 기준선과 비교한다. 사진상 서하 GPU 1의 75W 전력 제한과 GPU 0의 600W는 같은 시간 조건이 아니다. 직접 바꾸지 말고 사용한 조건을 기록한다.

**MMLU-Pro부터 실제 2문항 smoke — Qwen3-4B·8B, 출력 제약 v2**

A5000에서는 [v2 재실행 안내](smoke-v2.md)의 `scripts/run_backendai_smoke_v2.sh`를 권장한다. 제공 상한은 32,768이고 OFF/최종 답은 선택지 라벨만 생성하도록 제한한다. 기존 8,192토큰 실행과 출력 정책이 다르므로 새 폴더를 사용한다. 스크립트가 preflight, solo, 요약, 원문 검토표, 준비 검사, 실패 시 ZIP 저장을 처리한다.

일반 CLI를 직접 쓸 때의 A5000 예시:

```bash
cfg=configs/pilot_qwen3_4b_8b_v2.json
python -m handoff.cli preflight --config "$cfg" --dependency-profile gpu-cu128 --output runs/environment/preflight-v2.json
python -m handoff.cli prepare --dataset mmlupro --partition pilot --limit 2 --seed 20261022 --output data/mmlupro_val_v2.jsonl
python -m handoff.cli run --config "$cfg" --data data/mmlupro_val_v2.jsonl --output runs/mmlupro_val_v2 --backend transformers --stage solo
python -m handoff.cli summarize runs/mmlupro_val_v2
python -m handoff.cli export-review runs/mmlupro_val_v2
python -m handoff.cli check-solo runs/mmlupro_val_v2
```

`preflight.ready=true`는 실행 준비 점검이다. `check-solo`도 정답률이나 의미상 정답 노출을 판정하지 않는다. audit의 원문 재채점과 요약의 형식/길이 실패, 검토표의 실제 풀이를 함께 확인한다. v2는 단독 준비에 실패하면 handoff를 시작하지 않는다. 실제 자료를 mock backend에 넣으면 차단된다.

10문항으로 확대할 때는 새 data/runs 경로를 사용하고 먼저 solo를 수행한다. AIME 개발용 dataset 이름은 `aime2024`/`aime2025`, ZebraLogic은 `zebralogic`이다. MMLU-Pro evaluation은 test, ZebraLogic은 [퍼즐 단위 고정 holdout](datasets.md)을 사용한다. v2 finite는 이들 선택지/AIME 형식에 대응하며 임의의 자유 답변 자료에 자동 적용하지 않는다.

Conda urp의 일반 연구실 GPU 도우미도 기본 설정은 v2다. A5000의 CUDA 12.8 venv에서는 위 안내의 전용 스크립트를 사용한다. Conda 변수를 가짜로 지정해 기존 도우미를 통과시키지 않는다.

새 세션에서는 스토리지를 다시 연결하고 작업 경로로 이동한 뒤 `.venv/bin/activate`와 cache 환경변수를 다시 설정한다. 코드·환경·문항이 같을 때 같은 run 명령으로 완료 문항을 건너뛰며 재개할 수 있다. 업데이트 전 실행을 새 코드로 같은 폴더에 이어 붙이지 않는다.

Interactive에서 작동을 확인한 뒤 같은 이미지·자원·마운트·환경으로 Batch 명령을 구성한다. 온라인은 두 모델 상주 메모리와 양방향 실행을 별도로 검증한다. UI의 서버 불안정 공지에 따라 data, runs, config, 커밋/패키지 기록을 별도 저장소에도 주기적으로 백업한다. 모델 cache는 다시 받을 수 있지만 원문 연구 결과는 대체할 수 없다.
