import importlib.metadata
import sys
from types import SimpleNamespace

import pytest

from handoff.backend import MockTokenizer
from handoff.preflight import dependency_errors, preflight


def versions(monkeypatch, torch):
    installed = {
        "jinja2": "3.1.6",
        "torch": torch,
        "transformers": "5.20.2",
        "accelerate": "1.15.0",
        "datasets": "5.1.0",
    }
    monkeypatch.setattr(importlib.metadata, "version", lambda name: installed[name])


@pytest.mark.parametrize(
    "profile,torch",
    [
        ("gpu", "2.14.1+cu130"),
        ("gpu-cu128", "2.11.0+cu128"),
    ],
)
def test_dependency_profiles_accept_their_own_pins_and_reject_the_other(
    monkeypatch, profile, torch
):
    versions(monkeypatch, torch)
    assert dependency_errors(profile) == []
    other = "gpu" if profile == "gpu-cu128" else "gpu-cu128"
    errors = dependency_errors(other)
    assert len(errors) == 1 and "torch" in errors[0]


def test_cu128_profile_still_checks_shared_transformers_pin(monkeypatch):
    versions(monkeypatch, "2.11.0+cu128")
    version = importlib.metadata.version
    monkeypatch.setattr(
        importlib.metadata,
        "version",
        lambda name: "5.19.0" if name == "transformers" else version(name),
    )
    assert any("transformers" in error for error in dependency_errors("gpu-cu128"))


@pytest.mark.parametrize(
    "profile,cuda,expected_mismatch",
    [
        ("gpu-cu128", "12.8", False),
        ("gpu-cu128", "13.0", True),
        ("gpu-cu128", None, True),
        ("gpu", "13.0", False),
        ("gpu", "12.8", True),
    ],
)
@pytest.mark.parametrize("config", ["configs/pilot_qwen35.json", "configs/pilot_qwen35_v2.json"])
def test_preflight_records_profile_and_checks_actual_cuda_build(
    monkeypatch,
    profile,
    cuda,
    expected_mismatch,
    config,
):
    # No real CUDA, model weights or tokenizer download is used in this test.
    monkeypatch.setattr("handoff.preflight.dependency_errors", lambda _: [])
    monkeypatch.setitem(
        sys.modules,
        "torch",
        SimpleNamespace(
            version=SimpleNamespace(cuda=cuda),
            cuda=SimpleNamespace(is_available=lambda: False),
        ),
    )
    monkeypatch.setitem(
        sys.modules,
        "transformers",
        SimpleNamespace(
            AutoTokenizer=SimpleNamespace(from_pretrained=lambda *a, **kw: MockTokenizer()),
            Qwen3ForCausalLM=object(),
            Qwen3_5ForConditionalGeneration=object(),
        ),
    )
    result = preflight(config, dependency_profile=profile)
    assert result["dependency_profile"] == profile and result["torch_cuda"] == cuda
    assert any("CUDA 빌드 불일치" in e for e in result["errors"]) == expected_mismatch
    assert not result["ready"]  # A CPU mock must never be accepted as GPU-ready.
    if config.endswith("_v2.json"):
        assert all(m["finite_answer_roundtrip"] for m in result["models"])


def test_unknown_profile_fails_before_configuration_or_download():
    with pytest.raises(ValueError, match="프로필"):
        preflight("nonexistent.json", dependency_profile="typo")
