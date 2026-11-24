"""선택적 CPU 통합 검사: 작은 무작위 모델. 실제 모델 성능/CUDA 검사가 아니다."""

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from handoff.aime_actionable import READY  # noqa: E402
from handoff.aime_core_handoff import MARKER  # noqa: E402
from handoff.backend import ContextBudgetError, MockTokenizer, TransformersBackend  # noqa: E402
from handoff.core import MODELS  # noqa: E402
from handoff.evidence import EVIDENCE_CLOSE  # noqa: E402


def tiny_model(family):
    base = dict(
        vocab_size=256,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        max_position_embeddings=256,
        bos_token_id=1,
        eos_token_id=2,
        pad_token_id=0,
    )
    if family == "qwen3":
        return transformers.Qwen3ForCausalLM(transformers.Qwen3Config(**base))
    if family == "qwen35":
        text = dict(
            **base,
            layer_types=["linear_attention", "full_attention"],
            linear_key_head_dim=8,
            linear_value_head_dim=8,
            linear_num_key_heads=2,
            linear_num_value_heads=4,
            partial_rotary_factor=1.0,
            rope_parameters={"rope_type": "default", "mrope_section": [1, 1, 2]},
        )
        vision = dict(
            depth=1,
            hidden_size=16,
            intermediate_size=32,
            num_heads=2,
            out_hidden_size=32,
            num_position_embeddings=16,
        )
        return transformers.Qwen3_5ForConditionalGeneration(
            transformers.Qwen3_5Config(text_config=text, vision_config=vision)
        )
    text = dict(
        **base,
        vocab_size_per_layer_input=256,
        hidden_size_per_layer_input=8,
        global_head_dim=8,
        layer_types=["sliding_attention", "full_attention"],
        sliding_window=16,
    )
    return transformers.Gemma4ForConditionalGeneration(transformers.Gemma4Config(text_config=text))


@pytest.mark.parametrize(("key", "stop_text"), [
    ("qwen3_1_7b", None),
    ("qwen35_4b", None),
    ("gemma4_e2b", None),
    ("qwen3_4b", EVIDENCE_CLOSE),
    ("qwen3_4b", READY),
    ("qwen3_4b", MARKER),
])
def test_actual_generate_api_and_stop_sequence(monkeypatch, key, stop_text):
    spec = MODELS[key]
    model = tiny_model(spec.family).eval()

    class Tokenizer(MockTokenizer):
        model_max_length = 256
        pad_token_id = 0
        eos_token_id = 2

        def __call__(self, prompt, **kwargs):
            ids = torch.tensor([self.encode(prompt)])
            return transformers.BatchEncoding(
                {"input_ids": ids, "attention_mask": torch.ones_like(ids)}
            )

    backend = TransformersBackend.__new__(TransformersBackend)
    backend.torch, backend.spec, backend.device = torch, spec, "cpu"
    backend.tokenizer, backend.model = Tokenizer(), model
    # 이 테스트에서만 CUDA 측정을 무효화한다. 제품 경로는 여전히 CUDA를 요구한다.
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *args: None)
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda *args: None)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda *args: 0)
    prompt = "Q" + (stop_text or "")
    prompt_length = len(backend.tokenizer.encode(prompt))
    stopped = "trace" + (stop_text or spec.closing)
    if stop_text == READY:
        stopped = "a+b=n</relation><next>Sum counts over all choices of a.</next>"
    elif stop_text == MARKER:
        stopped = "Combine the disjoint case counts.\n" + MARKER
    wanted = backend.tokenizer.encode(stopped + "ignored")

    class ForceTokens(transformers.LogitsProcessor):
        def __call__(self, input_ids, scores):
            scores.fill_(float("-inf"))
            scores[0, wanted[input_ids.shape[-1] - prompt_length]] = 0
            return scores

    generate = model.generate

    def forced_generate(**kwargs):
        kwargs["logits_processor"].append(ForceTokens())
        return generate(**kwargs)

    monkeypatch.setattr(model, "generate", forced_generate)
    result = backend.generate(
        prompt,
        len(wanted),
        17,
        {"temperature": 0.6, "top_p": 0.95, "top_k": 20, "presence_penalty": 0.0},
        stop_think=True,
        stop_text=stop_text,
    )
    assert result["raw_text"] == stopped
    assert result["finish_reason"] == ("text_stop" if stop_text else "think_closed")
    assert result["first_forward_seconds"] is not None
    assert not model._forward_hooks and not model._forward_pre_hooks


def constrained_backend(monkeypatch, key):
    spec = MODELS[key]

    class Tokenizer(MockTokenizer):
        model_max_length = 256
        pad_token_id = 0
        eos_token_id = 2

        def __call__(self, prompt, **kwargs):
            ids = torch.tensor([self.encode(prompt)])
            return transformers.BatchEncoding(
                {"input_ids": ids, "attention_mask": torch.ones_like(ids)}
            )

    backend = TransformersBackend.__new__(TransformersBackend)
    backend.torch, backend.spec, backend.device = torch, spec, "cpu"
    backend.tokenizer, backend.model = Tokenizer(), tiny_model(spec.family).eval()
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *args: None)
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda *args: None)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda *args: 0)
    return backend


@pytest.mark.parametrize("key", ["qwen3_1_7b", "qwen35_4b", "gemma4_e2b"])
@pytest.mark.parametrize("thinking", [False, True])
def test_constrained_generation_blocks_prose_and_samples_label_from_logits(monkeypatch, key, thinking):
    backend = constrained_backend(monkeypatch, key)
    spec = backend.spec
    prefix = spec.opening + "R" + spec.closing if thinking else ""
    prefix_ids = backend.tokenizer.encode(prefix)

    class PreferProse(transformers.LogitsProcessor):
        def __call__(self, input_ids, scores):
            position = input_ids.shape[-1] - 1
            scores.fill_(-1000)
            if position < len(prefix_ids):
                scores[0, prefix_ids[position]] = 100
            else:
                # Unconstrained generation would emit L indefinitely. Of the
                # legal labels A/B, the model logits strongly prefer B.
                scores[0, ord("L")] = 100
                scores[0, ord("B")] = 50
            return scores

    generate = backend.model.generate

    def prefer_prose(**kwargs):
        kwargs["logits_processor"].insert(0, PreferProse())
        return generate(**kwargs)

    monkeypatch.setattr(backend.model, "generate", prefer_prose)
    result = backend.generate(
        "Q", 120, 17,
        {"temperature": 0.6, "top_p": 0.95, "top_k": 20, "presence_penalty": 0.0},
        answer_domain={"kind": "choice", "labels": ["A", "B"]}, thinking=thinking,
    )
    assert result["raw_text"] == prefix + "<answer>B</answer>"
    assert result["finish_reason"] == "answer_closed"
    assert result["answer_constraint"]["activation"] == ("after_think" if thinking else "immediate")
    assert not backend.model._forward_hooks and not backend.model._forward_pre_hooks


def test_constrained_on_does_not_fabricate_a_closed_trace_when_budget_runs_out(monkeypatch):
    backend = constrained_backend(monkeypatch, "qwen35_4b")

    class EndlessReasoning(transformers.LogitsProcessor):
        def __call__(self, input_ids, scores):
            scores.fill_(float("-inf"))
            scores[0, ord("R")] = 0
            return scores

    generate = backend.model.generate

    def endless(**kwargs):
        kwargs["logits_processor"].insert(0, EndlessReasoning())
        return generate(**kwargs)

    monkeypatch.setattr(backend.model, "generate", endless)
    result = backend.generate(
        "Q", 32, 17,
        {"temperature": 0.6, "top_p": 0.95, "top_k": 20, "presence_penalty": 0.0},
        answer_domain={"kind": "choice", "labels": ["A", "B"]}, thinking=True,
    )
    assert result["finish_reason"] == "length"
    assert result["raw_text"] == "R" * 32


def test_aime_grammar_stops_at_a_valid_three_digit_answer(monkeypatch):
    backend = constrained_backend(monkeypatch, "qwen3_1_7b")

    class PreferSeven(transformers.LogitsProcessor):
        def __call__(self, input_ids, scores):
            scores.fill_(-1000)
            scores[0, ord("7")] = 100
            return scores

    generate = backend.model.generate

    def seven(**kwargs):
        kwargs["logits_processor"].insert(0, PreferSeven())
        return generate(**kwargs)

    monkeypatch.setattr(backend.model, "generate", seven)
    result = backend.generate(
        "Q", 64, 17,
        {"temperature": 0.6, "top_p": 0.95, "top_k": 20, "presence_penalty": 0.0},
        answer_domain={"kind": "integer_range", "minimum": 0, "maximum": 999},
    )
    assert result["raw_text"] == "<answer>777</answer>"
    assert result["finish_reason"] == "answer_closed"


def test_context_budget_uses_remaining_positions_and_records_the_limit(monkeypatch):
    backend = constrained_backend(monkeypatch, "qwen3_1_7b")
    backend.model.config.max_position_embeddings = 24

    class Endless(transformers.LogitsProcessor):
        def __call__(self, input_ids, scores):
            scores.fill_(float("-inf"))
            scores[0, ord("R")] = 0
            return scores

    generate = backend.model.generate

    def endless(**kwargs):
        kwargs["logits_processor"].insert(0, Endless())
        return generate(**kwargs)

    monkeypatch.setattr(backend.model, "generate", endless)
    sampling = {"temperature": 0.6, "top_p": 0.95, "top_k": 20, "presence_penalty": 0.0}
    result = backend.generate("Q", 40960, 17, sampling, fit_context=True)
    assert result["output_tokens"] == 23 and result["finish_reason"] == "length"
    assert result["token_budget"] == {
        "requested_new_tokens": 40960, "effective_new_tokens": 23, "context_limit": 24,
    }
    with pytest.raises(ContextBudgetError):
        backend.generate("Q" * 24, 40960, 17, sampling, fit_context=True)
    with pytest.raises(ContextBudgetError):
        backend.generate("Q", 40960, 17, sampling)


def test_chunked_long_input_reads_every_token_and_preserves_answer_contract(monkeypatch):
    backend = constrained_backend(monkeypatch, "qwen3_1_7b")
    forwards = []
    handle = backend.model.register_forward_pre_hook(
        lambda model, args, kwargs: forwards.append(kwargs["input_ids"].shape[-1]),
        with_kwargs=True,
    )
    try:
        result = backend.generate(
            "Q" * 25, 64, 17,
            {"temperature": 0.6, "top_p": 0.95, "top_k": 20, "presence_penalty": 0.0},
            answer_domain={"kind": "choice", "labels": ["A"]}, prefill_chunk_size=8,
        )
    finally:
        handle.remove()
    assert result["raw_text"] == "<answer>A</answer>"
    assert result["input_tokens"] == 25 and result["prefill_chunk_size"] == 8
    assert forwards[:4] == [8, 8, 8, 1] and max(forwards) == 8


@pytest.mark.parametrize("natural", [False, True])
def test_bounded_thought_reserves_answer_in_same_generate_without_losing_prefix(monkeypatch, natural):
    backend = constrained_backend(monkeypatch, "qwen3_4b")
    prompt = "<think>\nSAVED DONOR PREFIX\n"
    forced_prefix = backend.tokenizer.encode("R</think>")
    calls = []
    class PreferReasoning(transformers.LogitsProcessor):
        def __call__(self, input_ids, scores):
            position = input_ids.shape[-1] - len(backend.tokenizer.encode(prompt))
            scores.fill_(-1000)
            if natural and position < len(forced_prefix):
                scores[0, forced_prefix[position]] = 100
            else:
                scores[0, ord("R")] = 100
                scores[0, ord("B")] = 50
            return scores
    generate = backend.model.generate
    def wrapped(**kwargs):
        calls.append(kwargs["input_ids"].clone())
        kwargs["logits_processor"].insert(0, PreferReasoning())
        return generate(**kwargs)
    monkeypatch.setattr(backend.model, "generate", wrapped)
    output = backend.generate(prompt, 8 + 8 + 64, 17,
                              {"temperature": 0.6, "top_p": 0.95, "top_k": 20, "presence_penalty": 0.0},
                              answer_domain={"kind": "choice", "labels": ["A", "B"]},
                              thinking=True, thinking_budget=8 if not natural else 16)
    assert output["raw_text"] == ("R" if natural else "R" * 8) + "</think><answer>B</answer>"
    assert output["finish_reason"] == "answer_closed" and len(calls) == 1
    assert backend.tokenizer.decode(calls[0][0].tolist()) == prompt
    assert output["bounded_thinking"]["forced_close"] is not natural
    assert output["bounded_thinking"]["trace_tokens"] == (1 if natural else 8)
    assert not backend.model._forward_hooks and not backend.model._forward_pre_hooks


def test_bounded_thought_rejects_missing_answer_reserve(monkeypatch):
    backend = constrained_backend(monkeypatch, "qwen3_4b")
    with pytest.raises(ContextBudgetError, match="예약"):
        backend.generate("Q", 25, 17,
                         {"temperature": 0.6, "top_p": 0.95, "top_k": 20, "presence_penalty": 0.0},
                         answer_domain={"kind": "choice", "labels": ["A", "B"]},
                         thinking=True, thinking_budget=8)
