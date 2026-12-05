from __future__ import annotations

import gc
import time

from . import aime_actionable, aime_core_handoff
from .core import MAX_MODEL_PARAMETERS, make_prompt
from .contracts import FiniteAnswerGrammar, constraint_metadata, domain_values
from .evidence import EVIDENCE_CLOSE, EVIDENCE_OPEN


class ContextBudgetError(ValueError):
    """A request cannot fit within the loaded model's configured context."""


def text_stop_seen(text, stop_text):
    if stop_text == aime_core_handoff.MARKER:
        return aime_core_handoff.stop_offset(text) is not None
    return aime_actionable.stop_seen(text, stop_text)


def generated_text_reached(tokenizer, ids, stop_text):
    if not stop_text:
        return False
    marker = aime_actionable.NEXT if stop_text == aime_actionable.READY else stop_text
    # Decode the full generated text only when a candidate delimiter is nearby.
    width = 64 if stop_text == aime_core_handoff.MARKER else len(marker)
    tail = ids[-width:]
    tail_text = tokenizer.decode(tail.tolist() if hasattr(tail, "tolist") else tail,
                                 skip_special_tokens=False)
    if stop_text == aime_core_handoff.MARKER:
        return text_stop_seen(tail_text, stop_text)
    if marker not in tail_text:
        return False
    if stop_text != aime_actionable.READY:
        return True
    raw = tokenizer.decode(ids.tolist() if hasattr(ids, "tolist") else ids, skip_special_tokens=False)
    return aime_actionable.stop_seen(raw, stop_text)


class MockTokenizer:
    """가중치 없는 배관 검사 전용. 실제 모델의 성능을 모사하지 않는다."""

    chat_template = "synthetic-test-only-v1"

    def encode(self, text, add_special_tokens=False):
        return list(text.encode("utf-8"))

    def decode(self, ids, skip_special_tokens=False):
        return bytes(ids).decode("utf-8", errors="replace")

    def apply_chat_template(
        self, messages, tokenize=False, add_generation_prompt=True, enable_thinking=True
    ):
        text = messages[0]["content"]
        if getattr(self, "family", "qwen3").startswith("qwen"):
            end = "<think>\n" if enable_thinking else "<think>\n\n</think>\n\n"
            return "<|im_start|>user\n" + text + "<|im_end|>\n<|im_start|>assistant\n" + end
        head = "<|turn>system\n<|think|><turn|>\n" if enable_thinking else ""
        return head + "<|turn>user\n" + text + "<turn|>\n<|turn>model\n"


class MockBackend:
    def __init__(self, spec, device="cpu", dtype="bfloat16"):
        self.spec = spec
        self.tokenizer = MockTokenizer()
        self.tokenizer.family = spec.family
        self.metadata = {
            "backend": "mock",
            "model": spec.key,
            "device": "cpu",
            "synthetic": True,
            "load_seconds": None,
        }

    def generate(self, prompt, max_new_tokens, seed, sampling, stop_think=False,
                 answer_domain=None, thinking=False, fit_context=False, prefill_chunk_size=None,
                 thinking_budget=None, stop_text=None, watch_thought=None):
        open_qwen = prompt.rfind("<think>") > prompt.rfind("</think>")
        thinking = open_qwen or "<|think|>" in prompt
        if thinking:
            trace = "First compare the stated facts.\n\nThen check the alternatives.\n\nConclude."
            if prompt.endswith(EVIDENCE_OPEN + "\n"):
                trace = "Check the differences within each pair." + EVIDENCE_CLOSE
            opening = (
                "" if open_qwen or prompt.rstrip().endswith(self.spec.opening.rstrip()) else self.spec.opening
            )
            text = opening + trace + self.spec.closing
            if not stop_think:
                text += "<answer>A</answer>"
        else:
            text = "<answer>A</answer>"
        if answer_domain is not None:
            text = text.replace("<answer>A</answer>",
                                "<answer>" + domain_values(answer_domain)[0] + "</answer>")
        bounded = None
        if thinking_budget is not None:
            trace_ids = self.tokenizer.encode(trace)
            forced = len(trace_ids) > thinking_budget
            trace_ids = trace_ids[:thinking_budget]
            text = (self.tokenizer.decode(trace_ids) + self.spec.closing
                    + "<answer>" + domain_values(answer_domain)[0] + "</answer>")
            bounded = {"limit": thinking_budget, "forced_close": forced,
                       "trace_tokens": len(trace_ids),
                       "termination": "budget" if forced else "natural"}
        if stop_text == aime_core_handoff.MARKER:
            text = text[:aime_core_handoff.stop_offset(text)]
        elif stop_text == aime_actionable.READY:
            prefix, sep, _ = text.partition(aime_actionable.NEXT)
            if sep and aime_actionable.stop_seen(prefix + sep, stop_text):
                text = prefix + sep
        elif stop_text and stop_text in text:
            text = text.partition(stop_text)[0] + stop_text
        ids = self.tokenizer.encode(text)[:max_new_tokens]
        observer_stopped = False
        if watch_thought is not None:
            for end in range(1, len(ids) + 1):
                if watch_thought(ids[:end]):
                    ids = ids[:end]
                    observer_stopped = True
                    break
        raw = self.tokenizer.decode(ids)
        result = {
            "ids": ids,
            "raw_text": raw,
            "text": raw,
            "input_tokens": len(self.tokenizer.encode(prompt)),
            "output_tokens": len(ids),
            "finish_reason": "length" if len(ids) >= max_new_tokens else "stop",
            "generation_seconds": None,
            "tokenization_seconds": None,
            "first_forward_seconds": None,
            "peak_allocated_bytes": None,
        }
        if text_stop_seen(raw, stop_text):
            result["finish_reason"] = "text_stop"
        if observer_stopped:
            result["finish_reason"] = "observer_stop"
        if answer_domain is not None:
            result["answer_constraint"] = constraint_metadata(answer_domain, thinking)
            if len(ids) < max_new_tokens:
                result["finish_reason"] = "answer_closed"
        if bounded is not None:
            result["bounded_thinking"] = bounded
        return result

    def close(self):
        pass


def weight_quantization_config(method):
    """INT8 weight-only storage: matmuls, activations and the KV cache stay in the
    compute dtype. Input embeddings and lm_head are left unquantized."""
    if method is None:
        return None
    if method != "int8_weight_only":
        raise ValueError("지원하지 않는 가중치 저장 방식: " + str(method))
    from torchao.quantization import Int8WeightOnlyConfig
    from transformers import TorchAoConfig

    return TorchAoConfig(quant_type=Int8WeightOnlyConfig(), modules_to_not_convert=["lm_head"])


class TransformersBackend:
    def __init__(self, spec, device="cuda:0", dtype="bfloat16", options=None):
        import torch
        import transformers
        from transformers import AutoTokenizer

        options = dict(options or {})
        if set(options) - {"weight_quantization", "kv_cache_gpu_token_limit"}:
            raise ValueError("알 수 없는 실행 옵션")
        self.weight_quantization = options.get("weight_quantization")
        # Requests longer than this keep their (unquantized) KV cache in CPU memory.
        self.kv_cache_gpu_token_limit = options.get("kv_cache_gpu_token_limit")

        if not device.startswith("cuda:") or not torch.cuda.is_available():
            raise RuntimeError(
                "실제 시간 실험은 명시적인 CUDA 장치가 필요합니다. 모의 실행은 --backend mock"
            )
        if dtype not in ("bfloat16", "float16"):
            raise ValueError("dtype은 bfloat16 또는 float16")
        if dtype == "bfloat16":
            with torch.cuda.device(device):
                if not torch.cuda.is_bf16_supported():
                    raise RuntimeError(
                        "이 GPU는 BF16을 지원하지 않습니다. 별도 설정에서 float16을 명시하세요"
                    )
        self.torch, self.spec, self.device = torch, spec, device
        started = time.perf_counter()
        # Initialize the CUDA allocator before parallel checkpoint loading starts.
        torch.empty(1, device=device)
        self.tokenizer = AutoTokenizer.from_pretrained(
            spec.repo, revision=spec.revision, trust_remote_code=False
        )
        architecture = getattr(transformers, spec.architecture)
        self.model = architecture.from_pretrained(
            spec.repo,
            revision=spec.revision,
            torch_dtype=getattr(torch, dtype),
            device_map={"": device},
            trust_remote_code=False,
            **({"quantization_config": weight_quantization_config(self.weight_quantization)}
               if self.weight_quantization else {}),
        ).eval()
        torch.cuda.synchronize(device)
        self.metadata = {
            "backend": "transformers",
            "model": spec.key,
            "repo": spec.repo,
            "revision": spec.revision,
            "device": device,
            "dtype": dtype,
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "gpu": torch.cuda.get_device_name(device),
            "load_seconds": time.perf_counter() - started,
            "stored_parameters": spec.parameters,
            "loaded_parameters": sum(p.numel() for p in self.model.parameters()),
            "generation_defaults": self.model.generation_config.to_dict(),
        }
        if options:
            self.metadata.update(weight_storage=self.weight_quantization or dtype,
                                 kv_cache_values="unquantized_" + dtype,
                                 kv_cache_gpu_token_limit=self.kv_cache_gpu_token_limit,
                                 weight_memory_bytes=self.model.get_memory_footprint())
        if self.metadata["loaded_parameters"] > MAX_MODEL_PARAMETERS:
            raise RuntimeError("실제로 적재한 매개변수 수가 9B 안전 한도를 초과했습니다")
        probe = "Return <answer>A</answer>."
        on = make_prompt(self.tokenizer, spec, probe, True)
        off = make_prompt(self.tokenizer, spec, probe, False)
        if on == off:
            raise RuntimeError("thinking ON/OFF가 동일한 템플릿을 생성했습니다")

    def generate(self, prompt, max_new_tokens, seed, sampling, stop_think=False,
                 answer_domain=None, thinking=False, fit_context=False, prefill_chunk_size=None,
                 thinking_budget=None, stop_text=None, watch_thought=None):
        from transformers import (
            LogitsProcessor,
            LogitsProcessorList,
            StoppingCriteria,
            StoppingCriteriaList,
            set_seed,
        )

        torch = self.torch
        allowed_stops = (
            EVIDENCE_CLOSE, "</plan>", aime_actionable.FIRST, aime_actionable.READY,
            aime_core_handoff.MARKER,
        )
        if stop_text is not None and (not stop_think or stop_text not in allowed_stops):
            raise ValueError("중간 근거 표시는 송신 풀이 중단 요청에서만 허용됩니다")
        if watch_thought is not None and (not stop_think or stop_text is not None):
            raise ValueError("The verifier needs its own live donor stopping request")
        started = time.perf_counter()
        inputs = self.tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to(
            self.device
        )
        input_len = inputs["input_ids"].shape[-1]
        prefill_options = (
            {"prefill_chunk_size": prefill_chunk_size}
            if prefill_chunk_size and input_len > prefill_chunk_size else {}
        )
        model_config = getattr(self.model.config, "text_config", self.model.config)
        limit = getattr(model_config, "max_position_embeddings", self.tokenizer.model_max_length)
        requested_tokens = max_new_tokens
        if fit_context:
            max_new_tokens = min(max_new_tokens, limit - input_len)
        if max_new_tokens < 1:
            raise ContextBudgetError(f"입력 {input_len} >= 컨텍스트 한도 {limit}")
        if input_len + max_new_tokens > limit:
            raise ContextBudgetError(
                f"입력+출력 예산 {input_len + max_new_tokens} > 컨텍스트 한도 {limit}"
            )
        tokenization_seconds = time.perf_counter() - started
        # Values stay unquantized; only their location changes. Decided from the
        # worst-case length before generation, so it never depends on the output.
        offload_kv = (getattr(self, "kv_cache_gpu_token_limit", None) is not None
                      and input_len + max_new_tokens > self.kv_cache_gpu_token_limit)
        cache_options = {"cache_implementation": "offloaded"} if offload_kv else {}
        closing_ids = self.tokenizer.encode(self.spec.closing, add_special_tokens=False)
        grammar = None
        if answer_domain is not None:
            if stop_think:
                raise ValueError("제공 추론 중단과 최종 답변 제약을 동시에 적용할 수 없습니다")
            grammar = FiniteAnswerGrammar(
                self.tokenizer, answer_domain, input_len, closing_ids, thinking
            )
            if max_new_tokens < grammar.max_answer_tokens:
                raise ContextBudgetError("토큰 예산이 완전한 답변 태그 생성에 필요한 길이보다 작습니다")
        if thinking_budget is not None:
            if (type(thinking_budget) is not int or thinking_budget < 1 or not thinking
                    or grammar is None or stop_think or self.spec.family != "qwen3"):
                raise ValueError("제한된 추가 풀이는 Qwen3의 열린 풀이와 유효한 답 문법이 필요합니다")
            if max_new_tokens < thinking_budget + len(closing_ids) + grammar.max_answer_tokens:
                raise ContextBudgetError("추가 풀이·닫기·최종 답변을 위한 예약 공간이 부족합니다")

        bounded = {"forced_close": False}

        class BoundedThought(LogitsProcessor):
            def __call__(self, input_ids, scores):
                # Natural closure activates the unchanged finite answer grammar.
                if grammar.node(input_ids) is not None:
                    return scores
                generated = input_ids.shape[-1] - input_len
                if generated < thinking_budget:
                    return scores
                position = generated - thinking_budget
                if position >= len(closing_ids):
                    raise RuntimeError("예약한 풀이 닫기 토큰이 실제 생성과 일치하지 않습니다")
                bounded["forced_close"] = True
                masked = scores.new_full(scores.shape, float("-inf"))
                masked[:, closing_ids[position]] = 0.0
                return masked

        text_stopped = observer_stopped = False

        class StopThink(StoppingCriteria):
            def __call__(self, input_ids, scores, **kwargs):
                nonlocal text_stopped, observer_stopped
                size = input_ids.shape[-1]
                if watch_thought is not None:
                    observer_stopped = watch_thought(input_ids[0, input_len:])
                    if observer_stopped:
                        return True
                if stop_text:
                    text_stopped = generated_text_reached(self_tokenizer, input_ids[0, input_len:], stop_text)
                    if text_stopped:
                        return True
                return (
                    size >= input_len + len(closing_ids)
                    and input_ids[0, -len(closing_ids) :].tolist() == closing_ids
                )

        class PresencePenalty(LogitsProcessor):
            def __call__(self, input_ids, scores):
                seen = input_ids[0, input_len:].unique()
                scores[0, seen] -= sampling.get("presence_penalty", 0.0)
                return scores

        class StopAnswer(StoppingCriteria):
            def __call__(self, input_ids, scores, **kwargs):
                return grammar.completed(input_ids)

        processors = LogitsProcessorList([PresencePenalty()])
        stops = StoppingCriteriaList()
        self_tokenizer = self.tokenizer
        if grammar is not None:
            if thinking_budget is not None:
                processors.append(BoundedThought())
            processors.append(grammar)
            stops.append(StopAnswer())
        elif stop_think:
            stops.append(StopThink())

        first_forward = {"start": None, "seconds": None}

        def pre_hook(module, args):
            if first_forward["start"] is None:
                torch.cuda.synchronize(self.device)
                first_forward["start"] = time.perf_counter()

        def post_hook(module, args, output):
            if first_forward["seconds"] is None:
                torch.cuda.synchronize(self.device)
                first_forward["seconds"] = time.perf_counter() - first_forward["start"]

        handles = [
            self.model.register_forward_pre_hook(pre_hook),
            self.model.register_forward_hook(post_hook),
        ]
        set_seed(seed)
        torch.cuda.reset_peak_memory_stats(self.device)
        torch.cuda.synchronize(self.device)
        started = time.perf_counter()
        try:
            with torch.inference_mode():
                output = self.model.generate(
                    **inputs,
                    do_sample=True,
                    max_new_tokens=max_new_tokens,
                    temperature=sampling["temperature"],
                    top_p=sampling["top_p"],
                    top_k=sampling["top_k"],
                    repetition_penalty=1.0,
                    logits_processor=processors,
                    stopping_criteria=stops,
                    pad_token_id=self.tokenizer.pad_token_id
                    if self.tokenizer.pad_token_id is not None
                    else self.tokenizer.eos_token_id,
                    **prefill_options,
                    **cache_options,
                )
            torch.cuda.synchronize(self.device)
            seconds = time.perf_counter() - started
        finally:
            for handle in handles:
                handle.remove()
        ids = output[0, input_len:].tolist()
        closed = stop_think and ids[-len(closing_ids) :] == closing_ids
        answer_closed = grammar is not None and grammar.completed(output)
        result = {
            "ids": ids,
            "raw_text": self.tokenizer.decode(ids, skip_special_tokens=False),
            "text": self.tokenizer.decode(ids, skip_special_tokens=True),
            "input_tokens": input_len,
            "output_tokens": len(ids),
            "finish_reason": "answer_closed" if answer_closed else "think_closed"
            if closed and not observer_stopped else "observer_stop" if observer_stopped
            else "text_stop" if text_stopped
            else ("length" if len(ids) == max_new_tokens else "eos"),
            "generation_seconds": seconds,
            "tokenization_seconds": tokenization_seconds,
            "first_forward_seconds": first_forward["seconds"],
            "peak_allocated_bytes": torch.cuda.max_memory_allocated(self.device),
        }
        if grammar is not None:
            result["answer_constraint"] = constraint_metadata(answer_domain, thinking)
        if getattr(self, "kv_cache_gpu_token_limit", None) is not None:
            result["kv_cache"] = "cpu_offloaded" if offload_kv else "gpu"
        if thinking_budget is not None:
            result["bounded_thinking"] = {
                "limit": thinking_budget, "forced_close": bounded["forced_close"],
                "trace_tokens": grammar.start - input_len - len(closing_ids)
                if grammar.start is not None else len(ids),
                "termination": "budget" if bounded["forced_close"] else "natural"
                if grammar.start is not None else "incomplete",
            }
        if fit_context:
            result["token_budget"] = {
                "requested_new_tokens": requested_tokens,
                "effective_new_tokens": max_new_tokens,
                "context_limit": limit,
            }
        if prefill_chunk_size is not None:
            result["prefill_chunk_size"] = prefill_options.get("prefill_chunk_size")
        return result

    def close(self):
        del self.model
        gc.collect()
        self.torch.cuda.empty_cache()


def create_backend(name, spec, device, dtype, options=None):
    if name == "mock":
        return MockBackend(spec, device, dtype)
    if options is None:
        return TransformersBackend(spec, device, dtype)
    return TransformersBackend(spec, device, dtype, options)


def cuda_memory_snapshot(devices):
    import torch

    result = []
    for device in sorted(set(devices)):
        torch.cuda.synchronize(device)
        free, total = torch.cuda.mem_get_info(device)
        result.append({
            "device": device, "free_bytes": free, "total_bytes": total,
            "allocated_bytes": torch.cuda.memory_allocated(device),
            "reserved_bytes": torch.cuda.memory_reserved(device),
            "peak_allocated_bytes": torch.cuda.max_memory_allocated(device),
        })
    return result
