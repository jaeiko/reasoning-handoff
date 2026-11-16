# GPU 환경별 자동 선택과 Git에 보존할 내용

2026-11-16 서하의 `6828588`/`e57adb2`/`6c1b706`에서 공통 감지 스크립트와 setup/run 도우미의 동적 프로필 선택이 반영됐다. 이어서 `7eb4557`/`23c28fa`/`47851e8`의 환경 검증·실패 증거·CPU 검사 수정도 반영했다. 이 기반 위에서 A5000 설치 호환성, NGC 제약 분리, 선택 커밋의 감지 코드 사용을 추가 보완했다.

## 공통 코드와 개인 환경

| 내용 | 저장 위치/정책 |
|---|---|
| 지원하는 패키지 버전·설치/감지 코드 | `pyproject.toml`, `src/handoff/preflight.py`, `scripts/`에 공유 |
| 모델·seed·생성 조건 | `configs/`에 공유, 변경 시 새 실험 |
| 실제 GPU 이름·드라이버·CUDA·할당 메모리 | `runs/`의 환경/실험 스냅샷에 기록, Git ignore |
| venv·다운로드 모델·데이터·실험 결과 | `.venv/`, `.venv-cu128/`, `models/`, `data/`, `runs/`는 Git ignore |
| 개인 토큰·선택값 | `.env`는 Git ignore. 자동으로 읽지는 않으며 필요한 환경변수만 셸에서 export |

서버별 실제 값과 공통 호환성 정의를 구분한다. 지원 프로필 코드 자체를 ignore하면 어느 버전을 설치·검증했는지 팀이 공유할 수 없다. 이미 추적하는 파일은 `.gitignore`를 추가하는 것만으로 추적이 해제되지 않는다. 개인 값은 분리하고, 공통 코드는 같은 코드에서 다른 프로필을 고르게 한다.

실제 GPU 정보와 `runs/environment/gpu-profile-*.json` 등이 현재 Git에 추적되지 않는 것도 확인했다. GPU 환경 스냅샷은 다른 장비의 설정을 덮어쓰는 파일이 아니라 실행 결과의 기록이다. 설치 스크립트는 호스트 NVIDIA 드라이버를 설치하거나 교체하지 않는다.

## 자동 감지와 명시적 선택

```bash
bash scripts/detect_gpu_profile.sh
```

기본 호출은 활성 Python의 `torch.version.cuda`를 읽고 드라이버가 해당 빌드를 지원하는지 확인한다. torch가 없거나 CPU 빌드이면 실행 환경으로 통과시키지 않는다. 설치 대상을 고를 때는 `bash scripts/detect_gpu_profile.sh --hardware`로 torch와 무관하게 nvidia-smi의 드라이버 CUDA 지원 상한을 읽는다. 이 상한은 실제 설치된 PyTorch 런타임 버전과 다르다. 설치 후에는 실제 torch 빌드와 드라이버를 다시 검사하고, preflight가 패키지·CUDA 연산까지 검증한다.

| 선택된 프로필 | 패키지/휠 | 실제 런타임 검증 |
|---|---|---|
| `gpu` | PyTorch 2.14.1+cu130 | CUDA 13.0 |
| `gpu-cu128` | PyTorch 2.11.0+cu128 | CUDA 12.8 |

기존 연구실의 torch CUDA 13.0은 `gpu`, A5000의 torch CUDA 12.8은 `gpu-cu128`로 선택된다. 드라이버 지원 상한이 12.9라면 설치 대상은 cu128이다. 감지 실패나 지원하지 않는 실제 torch 빌드에는 기본 프로필을 임의로 대입하지 않는다. 드라이버가 CUDA 13 이상을 지원하면 하드웨어 설치 선택에서는 지원 가능한 cu130을 고른다.

설치 대상을 바꾸거나 실행에 필요한 프로필을 명시할 때는 추적 파일을 편집하지 않고 다음 중 하나를 사용한다. 실행 모드에서는 지정한 프로필과 실제 torch/드라이버도 일치해야 하며, 명시적 지정으로 검사를 우회할 수 없다.

```bash
export HANDOFF_DEP_PROFILE=gpu-cu128
# 또는 해당 호출만 명시적으로 선택
bash scripts/detect_gpu_profile.sh gpu-cu128
```

직접 preflight CLI를 호출할 때는 기존 `--dependency-profile gpu` 또는 `gpu-cu128`을 사용한다. run 도우미들은 감지 결과를 이 옵션에 전달한다. 잘못된 로컬 선택도 preflight의 실제 버전 검사를 우회하지 않는다.

## 설치가 필요할 때

이미 정상인 환경에서 실험을 재실행할 때는 설치 스크립트를 다시 돌릴 필요가 없다. 최초 설치·복구가 필요한 전용 Conda 환경(예: urp/urp_qwen_smoke) 또는 venv에서만 다음을 실행한다.

```bash
bash scripts/server_setup.sh configs/pilot_qwen3_4b_8b_v2.json auto
```

마지막 인수에 `gpu`/`gpu-cu128`도 지정할 수 있다. 패키지 핀은 pyproject에서 읽고 공통 감지 스크립트의 프로필 휠 태그로 공식 PyTorch 저장소를 선택한다. 이 태그와 preflight 정의의 대응을 테스트한다. GPU 모델 이름이나 특정 연구실 호스트 이름으로 설치 버전을 결정하지 않는다.

NGC 전용 venv에서 pip 설치할 때는 이미지에서 상속된 `PIP_CONSTRAINT`/`PIP_BUILD_CONSTRAINT`만 해당 pip 명령 범위에서 분리한다. 프로젝트 버전 핀, pip 의존성 검사, 기존 TLS 인증서 설정은 유지한다. Conda에서는 기존 제약을 그대로 따른다. 기존 Backend.AI 안내의 `scripts/install_cu128.sh`는 `.venv-cu128`을 만들고 이 공통 설치기로 위임하는 호환 진입점이다.

감지 실패 때도 Backend.AI 도우미는 `logs/gpu-profile.log`, `run_status.json`, ZIP을 보존한다. 실제 설치 정보는 환경 로그·doctor·pip-freeze와 각 실험 manifest로 확인한다. CPU 테스트와 셸 경로 검사는 실제 GPU 모델 생성·속도 검증을 대신하지 않는다.

예약 실행기의 개인 환경 경로는 `HANDOFF_VENV`로 지정할 수 있다. 기본 후보에는 활성 venv/Conda 프로젝트 환경과 저장소의 프로필별 venv가 포함되고, CUDA torch 검사를 통과한 환경만 사용한다. 감지 스크립트도 원래 작업 폴더의 구버전 대신 선택한 고정 커밋의 worktree에서 읽는다. 자세한 안전한 예약 절차는 [모델 쌍·재실행 안내](model-pair-selection.md)를 따른다.

`15369a1`의 `smoke_qwen3.sh`도 별도 연구실 LogiQA 경로로 검토했다. 기본 Conda 이름은 urp_qwen_smoke이며 GPU 0 모니터링과 온라인 단계의 28,000MiB 여유 기준을 전제로 한다. 24GB A5000의 MMLU-Pro 예약 실행 경로를 이 스크립트로 대체하지 않는다. 공통 설치/실행 도우미는 이름이 다른 전용 Conda 환경도 허용한다.
