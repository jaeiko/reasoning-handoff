"""가중치 적재 전 서버·공식 템플릿 점검. GPU 생성 성공을 보장하지 않는다."""

from contextlib import ExitStack
import importlib.metadata
import os
import shutil

from .backend import create_backend, cuda_memory_snapshot
from .core import MODELS, make_prompt, parse_trace, read_json
from .runner import runtime_info, validate_config, warm_backend
from .prefix_budget import LEGACY_MESSAGE, prefix_budget_policy


DEPENDENCY_PROFILES = {"gpu": "13.0", "gpu-cu128": "12.8"}


def dependency_errors(profile):
    """Check exactly one declared extra, preserving the lab's existing pins."""
    if profile not in DEPENDENCY_PROFILES:
        raise ValueError(f"지원하지 않는 의존성 프로필: {profile}")
    try:
        from packaging.requirements import Requirement
    except ImportError:
        return [f"GPU 의존성 미설치: python -m pip install -e '.[{profile},dev]' 실행 필요"]
    errors = []
    for req in importlib.metadata.requires("reasoning-handoff") or []:
        requirement = Requirement(req)
        if requirement.marker and not requirement.marker.evaluate({"extra": profile}):
            continue
        try:
            version = importlib.metadata.version(requirement.name)
            if version not in requirement.specifier:
                errors.append(
                    f"패키지 버전 불일치: {requirement.name} {version}, 필요 {requirement.specifier}"
                )
        except importlib.metadata.PackageNotFoundError:
            errors.append(f"패키지 미설치: {requirement.name}")
    return errors


def check_template(spec, tokenizer):
    on = make_prompt(tokenizer, spec, "Compute 1 + 1.", True)
    off = make_prompt(tokenizer, spec, "Compute 1 + 1.", False)
    injected = make_prompt(tokenizer, spec, "Compute 1 + 1.", False, "The sum is two.")
    if on == off or not injected.rstrip().endswith(spec.closing):
        raise ValueError("ON/OFF 또는 닫힌 prefix 형식 검사 실패")
    opening = "" if on.rstrip().endswith(spec.opening.rstrip()) else spec.opening
    synthetic = opening + "A test trace.\n" + spec.closing + "<answer>2</answer>"
    parsed = parse_trace(tokenizer.encode(synthetic, add_special_tokens=False), tokenizer, spec, on)
    if parsed["status"] != "complete" or parsed["answer_text"] != "<answer>2</answer>":
        raise ValueError("추론·답변 분리 검사 실패")
    return {
        "model": spec.key,
        "repo": spec.repo,
        "revision": spec.revision,
        "on_suffix": on[-100:],
        "off_suffix": off[-100:],
        "injected_suffix": injected[-120:],
        "passed": True,
        "scope": "tokenizer_and_template_only_no_generation",
    }


def preflight(config_path, provider=None, receiver=None, dependency_profile="gpu",
              *, verify_residency=False, allow_legacy_boundary=False):
    if dependency_profile not in DEPENDENCY_PROFILES:
        raise ValueError(f"지원하지 않는 의존성 프로필: {dependency_profile}")
    config = validate_config(read_json(config_path))
    if bool(provider) != bool(receiver) or (provider and provider == receiver):
        raise ValueError("온라인 점검에는 서로 다른 provider/receiver 쌍이 필요합니다")
    if verify_residency and not provider:
        raise ValueError("--verify-residency에는 온라인 모델 쌍을 지정하세요")
    selected = [provider, receiver] if provider else config["models"]
    if any(k not in config["models"] for k in selected):
        raise ValueError("설정에 없는 모델")
    policy = prefix_budget_policy(
        config, online=bool(provider), allow_legacy_boundary=allow_legacy_boundary,
    )
    if not policy["ready"]:
        return {
            "ready": False, "scope": "prefix_budget_policy_before_gpu_or_download",
            "prefix_budget_policy": policy, "errors": [LEGACY_MESSAGE],
            "warnings": [], "models": [], "devices": [],
        }
    result = {
        "ready": False,
        "scope": "preflight_residency_and_short_warmup" if verify_residency
        else "preflight_no_weights_no_generation",
        "dependency_profile": dependency_profile,
        "expected_torch_cuda": DEPENDENCY_PROFILES[dependency_profile],
        "mode": "online_two_models_resident" if provider else "offline_one_model_at_a_time",
        "runtime": runtime_info(),
        "errors": [],
        "warnings": [],
        "models": [],
        "prefix_budget_policy": policy,
        "devices": [],
        "working_directory_free_bytes": shutil.disk_usage(os.getcwd()).free,
    }
    errors = result["errors"]
    if policy["legacy_opt_in"]:
        result["warnings"].append(LEGACY_MESSAGE)
    errors.extend(dependency_errors(dependency_profile))
    try:
        import torch
        import transformers
        from transformers import AutoTokenizer
    except ImportError as error:
        errors.append(str(error))
        return result
    result["torch_cuda"] = torch.version.cuda
    if torch.version.cuda != result["expected_torch_cuda"]:
        errors.append(
            f"PyTorch CUDA 빌드 불일치: {torch.version.cuda}, "
            f"프로필 {dependency_profile}에는 {result['expected_torch_cuda']} 필요"
        )
    if not torch.cuda.is_available():
        errors.append("CUDA 사용 불가. 드라이버와 CUDA용 PyTorch 설치를 확인하세요")
    else:
        for device in sorted({config["devices"][k] for k in selected}):
            try:
                with torch.cuda.device(device):
                    probe = torch.ones(1, device=device) + 1
                    torch.cuda.synchronize(device)
                    del probe
                    free, total = torch.cuda.mem_get_info(device)
                    keys = [k for k in selected if config["devices"][k] == device]
                    weights = [MODELS[k].parameters * 2 for k in keys]
                    estimate = sum(weights) if provider else max(weights)
                    bf16 = torch.cuda.is_bf16_supported()
                    result["devices"].append(
                        {
                            "device": device,
                            "name": torch.cuda.get_device_name(device),
                            "free_bytes": free,
                            "total_bytes": total,
                            "bf16_supported": bf16,
                            "compute_capability": list(torch.cuda.get_device_capability(device)),
                            "pytorch_cuda_arch_list": torch.cuda.get_arch_list(),
                            "weights_only_estimated_bytes": estimate,
                        }
                    )
                    if config["dtype"] == "bfloat16" and not bf16:
                        errors.append(
                            f"{device}: BF16 미지원. 별도 float16 설정과 새 실행 폴더가 필요합니다"
                        )
                    if free <= estimate:
                        result["warnings"].append(
                            f"{device}: 여유 메모리가 FP16/BF16 가중치 추정치 이하입니다. 실제 적재는 OOM일 수 있습니다"
                        )
            except (RuntimeError, ValueError, AssertionError) as error:
                errors.append(f"{device}: {error}")
    for key in selected:
        spec = MODELS[key]
        try:
            getattr(transformers, spec.architecture)
            tokenizer = AutoTokenizer.from_pretrained(
                spec.repo, revision=spec.revision, trust_remote_code=False
            )
            model_check = check_template(spec, tokenizer)
            if config.get("answer_policy") == "finite":
                from .contracts import FiniteAnswerGrammar

                max_tokens = []
                for domain in (
                    {"kind": "choice", "labels": list("ABCDEFGHIJ")},
                    {"kind": "integer_range", "minimum": 0, "maximum": 999},
                ):
                    grammar = FiniteAnswerGrammar(
                        tokenizer, domain, 0,
                        tokenizer.encode(spec.closing, add_special_tokens=False), False,
                    )
                    max_tokens.append(grammar.max_answer_tokens)
                model_check["finite_answer_roundtrip"] = True
                model_check["max_finite_answer_tokens"] = max(max_tokens)
                if config["receiver_max_new_tokens"] < max(max_tokens):
                    errors.append(f"{key}: 수신 예산이 답변 문법 길이보다 작습니다")
            result["models"].append(model_check)
        except Exception as error:
            errors.append(f"{key}: {type(error).__name__}: {error}")
    result["warnings"].append(
        "가중치 추정치는 KV 캐시·활성값·워크스페이스를 제외합니다. 짧은 워밍업과 긴 요청의 메모리 요구량은 다릅니다"
    )
    if verify_residency and not errors:
        devices = [config["devices"][key] for key in selected]
        probe = result["residency"] = {"models": [], "warmups": []}
        try:
            with ExitStack() as stack:
                models = {}
                for key in selected:
                    model = create_backend(
                        "transformers", MODELS[key], config["devices"][key], config["dtype"]
                    )
                    stack.callback(model.close)
                    models[key] = model
                    probe["models"].append(model.metadata)
                probe["after_load"] = cuda_memory_snapshot(devices)
                for key, model in models.items():
                    warm_backend(model, key, config)
                    probe["warmups"].append({"model": key, "devices": cuda_memory_snapshot(devices)})
        except (RuntimeError, OSError, ValueError) as error:
            errors.append(f"두 모델 상주 점검 실패: {type(error).__name__}: {error}")
    result["ready"] = not errors
    return result
