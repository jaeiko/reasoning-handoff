from __future__ import annotations

import contextlib
import dataclasses
import fcntl
import importlib.metadata
import json
import math
import os
import platform
import random
import re
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from .backend import ContextBudgetError, MockTokenizer, create_backend, cuda_memory_snapshot
from .core import (
    MAX_MODEL_PARAMETERS,
    MODELS,
    NOTHINKING_PREFILL,
    atomic_json,
    cut_trace,
    digest,
    evaluate_output,
    exposure_flag,
    make_free_generation_prompt,
    make_prompt,
    parse_continuation,
    parse_trace,
    question_prompt,
    read_json,
)
from .contracts import answer_domain, answer_value_valid
from .data import load_items
from .exposure import DETECTOR_VERSION, exposure_audit
from .plan import FG_ANSWER_TOKENS, FREE_GENERATION, planned_cases, solo_conditions
from .prefix_budget import LEGACY_MESSAGE, PrefixIntegrityError, prefix_budget_policy, validate_prefix_cut


def validate_config(config):
    required = {
        "models",
        "seeds",
        "ratios",
        "self_ratios",
        "boundary",
        "provider_max_new_tokens",
        "receiver_max_new_tokens",
        "online_provider_budgets",
        "dtype",
        "sampling",
        "devices",
    }
    optional = {
        "prompt_version", "answer_policy", "model_pair_policy",
        "source_failure_policy", "fit_context", "prefill_chunk_size", "nothinking_baseline",
        "receiver_free_generation",
    }
    if not required <= set(config) or set(config) - required - optional:
        raise ValueError(
            f"설정 키 불일치: 누락 {required - set(config)}, 추가 {set(config) - required - optional}"
        )
    version = config.get("prompt_version", 1)
    if isinstance(version, bool) or version not in (1, 2, 3) or not isinstance(version, int):
        raise ValueError("prompt_version은 정수 1, 2 또는 3이어야 합니다")
    if config.get("answer_policy", "prompt") not in ("prompt", "finite"):
        raise ValueError("answer_policy는 prompt 또는 finite")
    if config.get("source_failure_policy", "abort") not in ("abort", "record"):
        raise ValueError("source_failure_policy는 abort 또는 record")
    if type(config.get("fit_context", False)) is not bool:
        raise ValueError("fit_context는 boolean이어야 합니다")
    if type(config.get("receiver_free_generation", False)) is not bool:
        raise ValueError("receiver_free_generation은 boolean이어야 합니다")
    if config.get("receiver_free_generation") and (
        config.get("answer_policy") != "finite"
        or not all(MODELS[key].family == "qwen3" for key in config["models"] if key in MODELS)
    ):
        # The answer is reserved inside the same generation (bounded thinking), which
        # needs the finite answer grammar and Qwen3's open-thinking template.
        raise ValueError("receiver_free_generation은 Qwen3 모델과 answer_policy=finite가 필요합니다")
    if type(config.get("nothinking_baseline", False)) is not bool:
        raise ValueError("nothinking_baseline은 boolean이어야 합니다")
    chunk = config.get("prefill_chunk_size")
    if chunk is not None and (type(chunk) is not int or chunk < 1):
        raise ValueError("prefill_chunk_size는 양의 정수여야 합니다")
    if config.get("answer_policy") == "finite" and version not in (2, 3):
        raise ValueError("finite 답변 정책에는 prompt_version=2 또는 3이 필요합니다")
    if config.get("model_pair_policy", "any") not in ("any", "same_family"):
        raise ValueError("model_pair_policy는 any 또는 same_family")
    if (
        not isinstance(config["models"], list)
        or not config["models"]
        or len(set(config["models"])) != len(config["models"])
    ):
        raise ValueError("중복 없는 모델 목록이 필요합니다")
    if config["dtype"] not in ("bfloat16", "float16"):
        raise ValueError("dtype은 bfloat16 또는 float16")
    if set(config["devices"]) != set(config["models"]):
        raise ValueError("devices에는 models와 동일한 모델 키가 필요합니다")
    for key in config["models"]:
        if key not in MODELS:
            raise ValueError(f"등록되지 않은 모델: {key}")
        spec = MODELS[key]
        if spec.parameters > MAX_MODEL_PARAMETERS:
            raise ValueError("총 매개변수 9B 안전 한도 초과")
        if not isinstance(config["devices"][key], str) or not re.fullmatch(
            r"cuda:\d+", config["devices"][key]
        ):
            raise ValueError("명시적인 CUDA 장치를 지정하세요")
    if config.get("model_pair_policy") == "same_family":
        families = {(MODELS[key].family, MODELS[key].architecture) for key in config["models"]}
        if len(config["models"]) != 2 or len(families) != 1:
            raise ValueError("same_family 비교에는 같은 계열·구조의 두 등록 모델이 필요합니다")
    if not config["seeds"] or len(set(config["seeds"])) != len(config["seeds"]):
        raise ValueError("중복 없는 seed가 필요합니다")
    if any(isinstance(s, bool) or not isinstance(s, int) or not 0 <= s < 2**32 for s in config["seeds"]):
        raise ValueError("seed는 0 이상 2**32 미만 정수")
    for key in ("provider_max_new_tokens", "receiver_max_new_tokens"):
        if isinstance(config[key], bool) or not isinstance(config[key], int) or config[key] < 1:
            raise ValueError("토큰 예산은 양의 정수")
    for key in ("ratios", "self_ratios"):
        if (
            not config[key]
            or len(set(config[key])) != len(config[key])
            or any(
                isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x) or not 0 < x <= 1
                for x in config[key]
            )
        ):
            raise ValueError("절단 비율은 중복 없이 0 < ratio <= 1")
    if any(isinstance(n, bool) or not isinstance(n, int) or n < 1 for n in config["online_provider_budgets"]):
        raise ValueError("온라인 생성 예산은 양의 정수")
    if len(set(config["online_provider_budgets"])) != len(config["online_provider_budgets"]):
        raise ValueError("온라인 생성 예산은 중복될 수 없습니다")
    if config["boundary"] not in ("sentence", "sentence_budget", "token"):
        raise ValueError("boundary는 sentence, sentence_budget 또는 token이어야 합니다")
    if set(config["sampling"]) != {"on", "off"}:
        raise ValueError("sampling은 on/off 두 설정이 필요합니다")
    for mode in ("on", "off"):
        params = config["sampling"][mode]
        if set(params) != {"temperature", "top_p", "top_k", "presence_penalty"}:
            raise ValueError("sampling 키 불일치")
        # bool is an int subclass, but JSON true/false are not numeric settings.
        if any(
            isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v)
            for v in params.values()
        ):
            raise ValueError("sampling 값은 유한한 숫자여야 합니다")
        if (
            params["temperature"] <= 0
            or not 0 < params["top_p"] <= 1
            or isinstance(params["top_k"], bool)
            or not isinstance(params["top_k"], int)
            or params["top_k"] < 0
        ):
            raise ValueError("sampling 값 오류")
    return config


def runtime_info():
    versions = {}
    for package in ("torch", "transformers", "accelerate", "datasets"):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    try:
        gpu_result = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=uuid,name,memory.total,driver_version",
                "--format=csv,noheader",
            ],
            capture_output=True,
            text=True,
            timeout=10,
        )
        gpu_inventory = gpu_result.stdout.strip() if gpu_result.returncode == 0 else None
    except (OSError, subprocess.TimeoutExpired):
        gpu_inventory = None
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "packages": versions,
        "gpu_inventory": gpu_inventory,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "pytorch_alloc_conf": os.environ.get("PYTORCH_ALLOC_CONF"),
        "pytorch_cuda_alloc_conf": os.environ.get("PYTORCH_CUDA_ALLOC_CONF"),
        "all_packages": dict(
            sorted(
                (d.metadata["Name"], d.version)
                for d in importlib.metadata.distributions()
                if d.metadata["Name"]
            )
        ),
    }


def code_hash():
    return digest({p.name: p.read_text(encoding="utf-8") for p in sorted(Path(__file__).parent.glob("*.py"))})


def case_seed(seed, item_id, model):
    return int(digest([seed, item_id, model])[:8], 16)


class Store:
    def __init__(self, directory, config, items, backend, data_metadata=None):
        self.path = Path(directory)
        self.path.mkdir(parents=True, exist_ok=True)
        self.config, self.items, self.backend = config, items, backend
        self.identity = {
            "config": config,
            "data_digest": digest(items),
            "exposure_detector_version": DETECTOR_VERSION,
            "data_metadata": data_metadata,
            "dataset_counts": {
                name: sum(r["dataset"] == name for r in items)
                for name in {r["dataset"] for r in items}
            },
            "backend": backend,
            "code_digest": code_hash(),
            "runtime": runtime_info(),
            "models": {k: dataclasses.asdict(MODELS[k]) for k in config["models"]},
        }
        self.fingerprint = digest(self.identity)
        manifest = self.path / "manifest.json"
        if manifest.exists():
            if read_json(manifest)["fingerprint"] != self.fingerprint:
                raise ValueError(
                    "설정·자료·코드·실행 환경이 기존 실행과 다릅니다. 새 출력 폴더를 지정하세요"
                )
        else:
            atomic_json(
                manifest,
                {
                    "record_schema_version": 3 if config.get("prompt_version", 1) >= 2 else 2,
                    "fingerprint": self.fingerprint,
                    **self.identity,
                    "created_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                    "synthetic": backend == "mock",
                    "item_ids": [r["id"] for r in items],
                },
            )
        snapshot = self.path / "data_snapshot.json"
        if snapshot.exists():
            saved = read_json(snapshot)
            if saved.get("data_digest") != self.identity["data_digest"] or digest(
                saved.get("items")
            ) != self.identity["data_digest"]:
                raise ValueError("저장된 문항 스냅샷의 해시가 일치하지 않습니다")
        else:
            atomic_json(snapshot, {"data_digest": self.identity["data_digest"], "items": items})

    @property
    def strict(self):
        return self.config.get("prompt_version", 1) >= 2

    def question(self, item):
        return question_prompt(item, self.config.get("prompt_version", 1))

    def answer_kwargs(self, item, thinking):
        options = {"fit_context": True} if self.config.get("fit_context") else {}
        if self.config.get("prefill_chunk_size"):
            options["prefill_chunk_size"] = self.config["prefill_chunk_size"]
        if self.config.get("answer_policy") == "finite":
            options.update(answer_domain=answer_domain(item), thinking=thinking)
        return options

    def event(self, name, **fields):
        event = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "event": name,
            "pid": os.getpid(),
            "fingerprint": self.fingerprint,
            **fields,
        }
        path = self.path / "logs" / "events.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        line = json.dumps(event, ensure_ascii=False)
        with path.open("a", encoding="utf-8") as handle:
            handle.write(line + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        print(line, file=sys.stderr, flush=True)

    def case_path(self, key):
        return self.path / "records" / (digest(key) + ".json")

    def get(self, key):
        path = self.case_path(key)
        if not path.exists():
            return None
        row = read_json(path)
        if row.get("fingerprint") != self.fingerprint or row.get("key") != key:
            raise ValueError("기존 문항 기록의 실행 해시 또는 키가 일치하지 않습니다")
        return row

    def save(self, key, value):
        atomic_json(
            self.case_path(key),
            {
                "key": key,
                "fingerprint": self.fingerprint,
                "synthetic": self.backend == "mock",
                **value,
            },
        )
        self.event("case_saved", key=key, status=value["status"])

    def register_plan(self, pairs=(), *, online_free_generation=False, online_fg_only=False):
        path = self.path / "plan.json"
        previous = (
            read_json(path) if path.exists() else {"fingerprint": self.fingerprint, "cases": {}}
        )
        if previous["fingerprint"] != self.fingerprint:
            raise ValueError("실행 계획의 해시가 일치하지 않습니다")
        for provider, receiver in pairs or [(None, None)]:
            previous["cases"].update(planned_cases(
                self.config, self.items, provider, receiver,
                online_free_generation=online_free_generation,
                online_fg_only=online_fg_only,
            ))
        atomic_json(path, previous)


@contextlib.contextmanager
def locked(directory):
    path = Path(directory)
    path.mkdir(parents=True, exist_ok=True)
    with (path / ".lock").open("w") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError("같은 실행 폴더를 다른 프로세스가 사용 중입니다") from error
        yield


def warm_backend(model, key, config):
    prompt = make_prompt(model.tokenizer, MODELS[key], "Reply with <answer>A</answer>.", False)
    model.generate(prompt, 16, 0, config["sampling"]["off"])


def initialize_model(store, key, *, warmup=True):
    store.event("model_loading", model=key)
    model = create_backend(
        store.backend, MODELS[key], store.config["devices"][key], store.config["dtype"]
    )
    try:
        atomic_json(store.path / "environment" / (key + ".json"), model.metadata)
        if warmup:
            warm_backend(model, key, store.config)
            store.event("model_ready", model=key)
    except BaseException:
        model.close()
        raise
    return model


def judgment_fields(item, provider, receiver):
    """Fields an offline exposure judgment needs without the data snapshot."""
    return {
        "gold": item["answer"],
        "kind": item["kind"],
        "direction": None if provider is None else f"{provider}->{receiver}",
    }


def evaluation(output, item, thinking_off=True, strict=False):
    return evaluate_output(output, item, thinking_off, strict)


def fg_evaluation(scored, item, extra, strict):
    """Grade the answer after the receiver closed thinking.

    A thought stopped by the cap is a retained failure even when the answer
    generated after the forced close happens to be right; that prediction stays
    in answer_evaluation for error analysis.
    """
    result = evaluation(scored, item, False, strict)
    if extra["continuation"]["natural_close"]:
        return result
    return {**result, "correct": False if result["correct"] is not None else None,
            "full_reasoning_incomplete": True, "answer_evaluation": result}


def solo_key(item, key, seed, thinking):
    return ["solo_on" if thinking else "solo_off", item["id"], key, seed]


def record_solo(store, model, key, item, seed, thinking, *, nothinking=False):
    """One fresh request, shared by ordinary and paired prompt experiments."""
    identity = solo_key(item, key, seed, thinking)
    if nothinking:
        identity[0] = "solo_nothinking"
    if store.get(identity):
        return store.get(identity)
    prompt_started = time.perf_counter()
    prompt = make_prompt(
        model.tokenizer, MODELS[key], store.question(item), thinking,
        NOTHINKING_PREFILL if nothinking else None,
    )
    prompt_seconds = time.perf_counter() - prompt_started
    store.event("request_started", key=identity, prompt_version=store.config.get("prompt_version", 1),
                prompt_digest=digest(prompt))
    request_started = time.perf_counter()
    output = model.generate(
        prompt,
        store.config["provider_max_new_tokens"]
        if thinking
        else store.config["receiver_max_new_tokens"],
        case_seed(seed, item["id"], key),
        store.config["sampling"]["on" if thinking else "off"],
        **store.answer_kwargs(item, thinking),
    )
    request_seconds = prompt_seconds + time.perf_counter() - request_started
    trace_started = time.perf_counter()
    trace = (
        parse_trace(
            output["ids"], model.tokenizer, MODELS[key], prompt,
            allow_empty=store.config.get("source_failure_policy") == "record",
        )
        if thinking
        else None
    )
    trace_seconds = time.perf_counter() - trace_started
    scored_output = dict(output)
    if thinking:
        scored_output["text"] = trace["answer_text"]
        scored_output["answer_raw_text"] = trace.get("answer_raw_text", "")
    cuts, cut_seconds = {}, {}
    if trace and trace["status"] == "complete":
        for ratio in sorted(
            set(store.config["ratios"] + store.config["self_ratios"])
        ):
            try:
                cut_started = time.perf_counter()
                cuts[str(ratio)] = cut_trace(
                    trace["ids"],
                    model.tokenizer,
                    ratio,
                    store.config["boundary"],
                )
                cut_seconds[str(ratio)] = time.perf_counter() - cut_started
                # Full detector output for offline judgment, for every prompt version.
                cuts[str(ratio)]["exposure"] = exposure_audit(
                    cuts[str(ratio)]["text"], item["answer"], item["kind"]
                )
            except ValueError as error:
                cuts[str(ratio)] = {"error": str(error)}
    store.save(
        identity,
        {
            "status": "completed",
            "solo_request_seconds": request_seconds if store.backend != "mock" else None,
            "solo_prompt_seconds": prompt_seconds if store.backend != "mock" else None,
            "trace_parse_seconds": trace_seconds if store.backend != "mock" else None,
            "request_time_scope": "prompt_and_backend_request_excludes_logging_grading_loading",
            "item_id": item["id"],
            "dataset": item["dataset"],
            "condition": identity[0],
            "receiver": key,
            "provider": None,
            **judgment_fields(item, None, key),
            "seed": seed,
            "receiver_thinking": thinking,
            "prompt": prompt,
            "generation": output,
            "trace": trace,
            "cuts": cuts,
            "cut_processing_seconds": cut_seconds if store.backend != "mock" else None,
            "evaluation": evaluation(scored_output, item, not thinking, store.strict),
        },
    )


def offline_solos(store, selected=None):
    for key in selected or store.config["models"]:
        if all(
            store.get([condition, item["id"], key, seed])
            for item in store.items
            for seed in store.config["seeds"]
            for condition in solo_conditions(store.config)
        ):
            continue
        model = initialize_model(store, key)
        try:
            for item in store.items:
                for seed in store.config["seeds"]:
                    for condition in solo_conditions(store.config):
                        record_solo(store, model, key, item, seed, condition == "solo_on",
                                    nothinking=condition == "solo_nothinking")
        finally:
            model.close()


def context_limit(model):
    """The loaded model's finite context (the mock backend has none of its own)."""
    if hasattr(model, "model"):
        config = getattr(model.model.config, "text_config", model.model.config)
        value = getattr(config, "max_position_embeddings", None)
    else:
        value = 40960
    if type(value) is not int or value < 1:
        raise ValueError("유한한 모델 문맥 한도를 확인할 수 없습니다")
    return value


def free_generation_budget(model, spec, prompt, requested):
    """Thought cap: solo ON's cap, shortened so closing and answer still fit."""
    closing = len(model.tokenizer.encode(spec.closing, add_special_tokens=False))
    input_tokens = len(model.tokenizer.encode(prompt, add_special_tokens=False))
    limit = context_limit(model)
    available = limit - input_tokens - FG_ANSWER_TOKENS - closing
    return {
        "requested_thought_tokens": requested,
        "effective_thought_tokens": min(requested, available),
        "closing_tokens": closing,
        "answer_tokens": FG_ANSWER_TOKENS,
        "input_tokens": input_tokens,
        "context_limit": limit,
    }


def offline_handoffs(store, selected=None, *, free_generation=False):
    """Offline receivers on saved donor cuts.

    free_generation=False: the prefix is a closed trace and the receiver answers
    with thinking OFF (force answer). free_generation=True: the same cut opens the
    receiver's thinking block and the receiver continues until it closes thinking
    itself or reaches its token/context limit (conditions handoff_fg / self_fg).
    """
    # 제공 모델의 가중치는 필요 없다. 저장된 원래 토큰 경계와 prefix를 재사용한다.
    if free_generation and not store.config.get("receiver_free_generation"):
        raise ValueError("receiver_free_generation이 켜진 설정에서만 free generation을 실행합니다")
    kinds = tuple(FREE_GENERATION) if free_generation else ("handoff", "self")
    suffix = "_fg" if free_generation else ""
    tokenizers = {}
    for receiver in selected or store.config["models"]:
        planned = planned_cases(store.config, store.items).values()
        targets = [
            r
            for r in planned
            if r["receiver"] == receiver and r["condition"] in kinds
        ]
        if all(store.get(r["key"]) for r in targets):
            continue
        for provider in store.config["models"]:
            for item in store.items:
                for seed in store.config["seeds"]:
                    if store.get(solo_key(item, provider, seed, True)) is None:
                        raise ValueError(
                            f"제공 trace 누락: solo 단계를 먼저 모든 모델에 대해 완료하세요 "
                            f"(provider={provider!r}, item={item['id']!r}, seed={seed})"
                        )
        model = initialize_model(store, receiver)
        tokenizers[receiver] = model.tokenizer
        try:
            for provider in store.config["models"]:
                ratios = (
                    store.config["self_ratios"] if provider == receiver else store.config["ratios"]
                )
                for item in store.items:
                    for seed in store.config["seeds"]:
                        source = store.get(solo_key(item, provider, seed, True))
                        if source is None:
                            raise ValueError(
                                f"제공 trace 누락: solo 단계를 먼저 모든 모델에 대해 완료하세요 "
                                f"(provider={provider!r}, item={item['id']!r}, seed={seed})"
                            )
                        for ratio in ratios:
                            processing_started = time.perf_counter()
                            condition = ("self" if provider == receiver else "handoff") + suffix
                            identity = [condition, item["id"], provider, receiver, seed, ratio]
                            if store.get(identity):
                                continue
                            common = {
                                "item_id": item["id"],
                                "dataset": item["dataset"],
                                "condition": condition,
                                "provider": provider,
                                "receiver": receiver,
                                "seed": seed,
                                "ratio": ratio,
                                **judgment_fields(item, provider, receiver),
                                "receiver_thinking": free_generation,
                                "timing_regime": "offline_cached_prefix",
                                "source_record_key": source["key"],
                                "source_record_digest": digest(source),
                            }
                            cut = source["cuts"].get(str(ratio))
                            if not cut or "error" in cut:
                                failed_processing = time.perf_counter() - processing_started
                                store.save(
                                    identity,
                                    {
                                        **common,
                                        "status": "invalid_source",
                                        "evaluation": {
                                            "correct": None if item["kind"] == "olympiad" else False
                                        },
                                        "reason": source["trace"]["status"]
                                        if not cut
                                        else cut["error"],
                                        "handoff_processing_seconds": failed_processing
                                        if store.backend != "mock" else None,
                                    },
                                )
                                continue
                            prefix = cut["text"]
                            if provider not in tokenizers:
                                if store.backend == "mock":
                                    tokenizers[provider] = MockTokenizer()
                                else:
                                    from transformers import AutoTokenizer

                                    spec = MODELS[provider]
                                    tokenizers[provider] = AutoTokenizer.from_pretrained(
                                        spec.repo, revision=spec.revision,
                                        trust_remote_code=False,
                                    )
                            validate_prefix_cut(
                                cut, source["trace"]["ids"], ratio, store.config["boundary"],
                                trace_text=source["trace"]["text"],
                                tokenizer=tokenizers[provider],
                            )
                            processing_before_log = time.perf_counter() - processing_started
                            store.event("request_started", key=identity,
                                        prompt_version=store.config.get("prompt_version", 1))
                            prompt_started = time.perf_counter()
                            if free_generation:
                                prompt = make_free_generation_prompt(
                                    model.tokenizer, MODELS[receiver], store.question(item), prefix,
                                )
                            else:
                                prompt = make_prompt(
                                    model.tokenizer,
                                    MODELS[receiver],
                                    store.question(item),
                                    False,
                                    prefix,
                                )
                            # Durable event logging is outside the request measurement.
                            processing_seconds = time.perf_counter() - prompt_started
                            processing_seconds += processing_before_log
                            request_started = time.perf_counter()
                            options = store.answer_kwargs(item, free_generation)
                            max_new_tokens = store.config["receiver_max_new_tokens"]
                            fg_budget = None
                            if free_generation:
                                # The continued thought gets solo ON's cap, shortened only
                                # by the context; closing and answer are reserved in the
                                # SAME generation, so a capped thought still yields an answer.
                                fg_budget = free_generation_budget(
                                    model, MODELS[receiver], prompt,
                                    store.config["provider_max_new_tokens"],
                                )
                                effective = fg_budget["effective_thought_tokens"]
                                options.pop("fit_context", None)
                                options["thinking_budget"] = effective
                                max_new_tokens = (effective + fg_budget["closing_tokens"]
                                                  + FG_ANSWER_TOKENS)
                            try:
                                if fg_budget and fg_budget["effective_thought_tokens"] < 1:
                                    raise ContextBudgetError(
                                        "추가 풀이와 최종 답변 예약 공간을 함께 확보할 수 없습니다"
                                    )
                                output = model.generate(
                                    prompt,
                                    max_new_tokens,
                                    case_seed(seed, item["id"], receiver),
                                    store.config["sampling"]["on" if free_generation else "off"],
                                    **options,
                                )
                                receiver_request_seconds = time.perf_counter() - request_started
                            except ContextBudgetError as error:
                                # A free-generation context shortfall is a retained failure
                                # of that condition, never a reason to stop the whole run.
                                if (store.config.get("source_failure_policy") != "record"
                                        and not free_generation):
                                    raise
                                store.save(identity, {
                                    **common,
                                    "status": "invalid_source",
                                    "evaluation": {
                                        "correct": None if item["kind"] == "olympiad" else False,
                                    },
                                    "reason": "receiver_context_limit",
                                    "detail": str(error),
                                    **({"free_generation_budget": fg_budget} if fg_budget else {}),
                                    "handoff_processing_seconds": processing_seconds
                                    if store.backend != "mock" else None,
                                    "failed_receiver_request_seconds": time.perf_counter()
                                    - request_started if store.backend != "mock" else None,
                                })
                                continue
                            scored = output
                            extra = {}
                            if free_generation:
                                continuation = parse_continuation(
                                    output["ids"], model.tokenizer, MODELS[receiver]
                                )
                                scored = {**output, "text": continuation["answer_text"],
                                          "answer_raw_text": continuation.get("answer_raw_text", "")}
                                bounded = output.get("bounded_thinking") or {}
                                natural = bounded.get("termination") == "natural"
                                extra = {
                                    "free_generation_budget": fg_budget,
                                    "continuation": {
                                        "status": continuation["status"],
                                        "tokens": len(continuation["ids"]),
                                        "text": continuation["text"],
                                        "termination": bounded.get("termination"),
                                        "natural_close": natural,
                                        # A cap is not a minimum: closing at once is valid.
                                        "zero_additional_thought": not continuation["text"].strip(),
                                    },
                                }
                            store.save(
                                identity,
                                {
                                    **common,
                                    **extra,
                                    "status": "completed",
                                    "prompt": prompt,
                                    "prefix": cut,
                                    "receiver_prefix_tokens": len(
                                        model.tokenizer.encode(prefix, add_special_tokens=False)
                                    ),
                                    "source_full_generation_seconds": source["generation"][
                                        "generation_seconds"
                                    ],
                                    "generation": output,
                                    "receiver_request_seconds": receiver_request_seconds
                                    if store.backend != "mock" else None,
                                    "handoff_processing_seconds": processing_seconds
                                    if store.backend != "mock" else None,
                                    "evaluation": fg_evaluation(scored, item, extra, store.strict)
                                    if free_generation
                                    else evaluation(scored, item, strict=store.strict),
                                    "gold_surface_match": exposure_flag(
                                        prefix, item["answer"], item["kind"]
                                    ),
                                    "exposure": exposure_audit(
                                        prefix, item["answer"], item["kind"]
                                    ),
                                    "human_trace_error": None,
                                    "human_answer_exposure": None,
                                    "online_end_to_end_seconds": None,
                                },
                            )
        finally:
            model.close()


def _run_online_pairs(store, pairs):
    pending = [
        (provider, receiver) for provider, receiver in pairs
        if any(store.get(row["key"]) is None for row in planned_cases(
            store.config, store.items, provider, receiver
        ).values())
    ]
    if not pending:
        return
    keys = list(dict.fromkeys(key for pair in pending for key in pair))
    with contextlib.ExitStack() as stack:
        models = {}
        for key in keys:
            models[key] = initialize_model(store, key, warmup=False)
            stack.callback(models[key].close)
        devices = [store.config["devices"][key] for key in keys]
        memory = None
        if store.backend != "mock":
            name = "bidirectional" if len(pairs) > 1 else "__".join(pairs[0])
            memory_path = store.path / "environment" / f"online-memory-{name}.json"
            memory = {"models": keys, "after_load": cuda_memory_snapshot(devices), "warmups": []}
            atomic_json(memory_path, memory)
        for key, model in models.items():
            warm_backend(model, key, store.config)
            store.event("model_ready", model=key)
            if memory is not None:
                memory["warmups"].append({"model": key, "devices": cuda_memory_snapshot(devices)})
                atomic_json(memory_path, memory)
        for provider, receiver in pending:
            store.event("online_direction_started", provider=provider, receiver=receiver)
            online_pair(store, provider, receiver, models[provider], models[receiver])


def online_pair(store, provider, receiver, source, target):
    for item in store.items:
        for seed in store.config["seeds"]:
            jobs = [(kind, None) for kind in solo_conditions(store.config)] + [
                ("handoff", n) for n in store.config["online_provider_budgets"]
            ]
            random.Random(case_seed(seed, item["id"], provider + receiver)).shuffle(jobs)
            for condition, budget in jobs:
                identity = ["online", condition, item["id"], provider, receiver, seed, budget]
                if store.get(identity):
                    continue
                # Durable logging stays outside the measured request interval.
                store.event("request_started", key=identity)
                started = time.perf_counter()
                common = {
                    "item_id": item["id"],
                    "dataset": item["dataset"],
                    "condition": "online_" + condition,
                    "provider": provider,
                    "receiver": receiver,
                    "seed": seed,
                    "budget": budget,
                    **judgment_fields(item, provider if condition == "handoff" else None, receiver),
                    "timing_regime": "two_models_resident_warm",
                    "initial_load_included": False,
                }
                donor = None
                trace = None  # handoff 분기에서만 할당되므로 명시적으로 초기화
                prompt_source = None
                donor_finished = None
                if condition == "handoff":
                    prompt_source = make_prompt(
                        source.tokenizer, MODELS[provider], store.question(item), True
                    )
                    donor = source.generate(
                        prompt_source,
                        budget,
                        case_seed(seed, item["id"], provider),
                        store.config["sampling"]["on"],
                        stop_think=True,
                    )
                    donor_finished = time.perf_counter()
                    trace = parse_trace(
                        donor["ids"],
                        source.tokenizer,
                        MODELS[provider],
                        prompt_source,
                        allow_partial=True,
                    )
                    try:
                        if trace["status"] == "partial" and donor["finish_reason"] != "length":
                            raise ValueError("donor_early_stop")
                        prefix = cut_trace(trace["ids"], source.tokenizer, 1.0, "token")
                    except PrefixIntegrityError:
                        raise
                    except ValueError as error:
                        failed_at = time.perf_counter()
                        store.save(
                            identity,
                            {
                                **common,
                                "status": "invalid_source",
                                "donor_generation": donor,
                                "donor_trace_status": trace["status"],
                                "evaluation": {
                                    "correct": None if item["kind"] == "olympiad" else False
                                },
                                "donor_prompt": prompt_source,
                                "reason": str(error),
                                "online_end_to_end_seconds": None
                                if store.backend == "mock"
                                else failed_at - started,
                                "online_timing": None if store.backend == "mock" else {
                                    "donor_request_seconds": donor_finished - started,
                                    "handoff_processing_seconds": failed_at - donor_finished,
                                    "receiver_request_seconds": None,
                                    "solo_prompt_seconds": None,
                                },
                            },
                        )
                        continue
                    prompt = make_prompt(
                        target.tokenizer,
                        MODELS[receiver],
                        store.question(item),
                        False,
                        prefix["text"],
                    )
                    thinking = False
                else:
                    thinking = condition == "solo_on"
                    prefix = None
                    prompt = make_prompt(
                        target.tokenizer, MODELS[receiver], store.question(item), thinking,
                        NOTHINKING_PREFILL if condition == "solo_nothinking" else None,
                    )
                receiver_started = time.perf_counter()
                output = target.generate(
                    prompt,
                    store.config["provider_max_new_tokens"]
                    if thinking
                    else store.config["receiver_max_new_tokens"],
                    case_seed(seed, item["id"], receiver),
                    store.config["sampling"]["on" if thinking else "off"],
                    **store.answer_kwargs(item, thinking),
                )
                finished = time.perf_counter()
                scored_output = dict(output)
                if thinking:
                    parsed = parse_trace(
                        output["ids"], target.tokenizer, MODELS[receiver], prompt,
                        allow_empty=store.config.get("source_failure_policy") == "record",
                    )
                    scored_output["text"] = parsed["answer_text"]
                    scored_output["answer_raw_text"] = parsed.get("answer_raw_text", "")
                store.save(
                    identity,
                    {
                        **common,
                        "status": "completed",
                        "receiver_thinking": thinking,
                        "prompt": prompt,
                        "prefix": prefix,
                        "donor_generation": donor,
                        "donor_prompt": prompt_source,
                        "donor_trace_status": trace["status"] if donor else None,
                        "generation": output,
                        "evaluation": evaluation(scored_output, item, not thinking, store.strict),
                        "online_end_to_end_seconds": None
                        if store.backend == "mock"
                        else finished - started,
                        "online_timing": None if store.backend == "mock" else {
                            "donor_request_seconds": donor_finished - started
                            if donor_finished is not None else None,
                            "handoff_processing_seconds": receiver_started - donor_finished
                            if donor_finished is not None else None,
                            "receiver_request_seconds": finished - receiver_started,
                            "solo_prompt_seconds": receiver_started - started
                            if donor_finished is None else None,
                        },
                        "gold_surface_match": exposure_flag(
                            prefix["text"], item["answer"], item["kind"]
                        )
                        if prefix
                        else None,
                        **({"exposure": exposure_audit(
                            prefix["text"], item["answer"], item["kind"]
                        )} if prefix else {}),
                        "human_trace_error": None,
                        "human_answer_exposure": None,
                    },
                )


def _run_online_fg_pairs(store, pairs):
    pending = [
        (provider, receiver) for provider, receiver in pairs
        if any(
            store.get(row["key"]) is None
            for row in planned_cases(
                store.config, store.items, provider, receiver, online_free_generation=True
            ).values()
            if row["condition"] == "online_handoff_fg"
        )
    ]
    if not pending:
        return
    keys = list(dict.fromkeys(key for pair in pending for key in pair))
    with contextlib.ExitStack() as stack:
        models = {}
        for key in keys:
            models[key] = initialize_model(store, key, warmup=False)
            stack.callback(models[key].close)
        devices = [store.config["devices"][key] for key in keys]
        memory = None
        if store.backend != "mock":
            name = "bidirectional" if len(pairs) > 1 else "__".join(pairs[0])
            memory_path = store.path / "environment" / f"online-fg-memory-{name}.json"
            memory = {"models": keys, "after_load": cuda_memory_snapshot(devices), "warmups": []}
            atomic_json(memory_path, memory)
        for key, model in models.items():
            warm_backend(model, key, store.config)
            store.event("model_ready", model=key)
            if memory is not None:
                memory["warmups"].append({"model": key, "devices": cuda_memory_snapshot(devices)})
                atomic_json(memory_path, memory)
        for provider, receiver in pending:
            store.event("online_direction_started", provider=provider, receiver=receiver)
            online_pair_fg(store, provider, receiver, models[provider], models[receiver])


def online_pair_fg(store, provider, receiver, source, target):
    """Online free generation: the donor is generated live under a token budget
    (identical to online force), then the receiver continues the delivered
    prefix inside an open thinking block instead of answering at once."""
    for item in store.items:
        for seed in store.config["seeds"]:
            for budget in store.config["online_provider_budgets"]:
                identity = ["online", "handoff_fg", item["id"], provider, receiver, seed, budget]
                if store.get(identity):
                    continue
                # Durable logging stays outside the measured request interval.
                store.event("request_started", key=identity)
                started = time.perf_counter()
                common = {
                    "item_id": item["id"],
                    "dataset": item["dataset"],
                    "condition": "online_handoff_fg",
                    "provider": provider,
                    "receiver": receiver,
                    "seed": seed,
                    "budget": budget,
                    **judgment_fields(item, provider, receiver),
                    "timing_regime": "two_models_resident_warm",
                    "initial_load_included": False,
                }
                prompt_source = make_prompt(
                    source.tokenizer, MODELS[provider], store.question(item), True
                )
                donor = source.generate(
                    prompt_source,
                    budget,
                    case_seed(seed, item["id"], provider),
                    store.config["sampling"]["on"],
                    stop_think=True,
                )
                donor_finished = time.perf_counter()
                trace = parse_trace(
                    donor["ids"],
                    source.tokenizer,
                    MODELS[provider],
                    prompt_source,
                    allow_partial=True,
                )
                try:
                    if trace["status"] == "partial" and donor["finish_reason"] != "length":
                        raise ValueError("donor_early_stop")
                    prefix = cut_trace(trace["ids"], source.tokenizer, 1.0, "token")
                except PrefixIntegrityError:
                    raise
                except ValueError as error:
                    failed_at = time.perf_counter()
                    store.save(
                        identity,
                        {
                            **common,
                            "status": "invalid_source",
                            "donor_generation": donor,
                            "donor_trace_status": trace["status"],
                            "evaluation": {
                                "correct": None if item["kind"] == "olympiad" else False
                            },
                            "donor_prompt": prompt_source,
                            "reason": str(error),
                            "online_end_to_end_seconds": None
                            if store.backend == "mock"
                            else failed_at - started,
                            "online_timing": None if store.backend == "mock" else {
                                "donor_request_seconds": donor_finished - started,
                                "handoff_processing_seconds": failed_at - donor_finished,
                                "receiver_request_seconds": None,
                                "solo_prompt_seconds": None,
                            },
                        },
                    )
                    continue
                prompt = make_free_generation_prompt(
                    target.tokenizer, MODELS[receiver], store.question(item), prefix["text"],
                )
                fg_budget = free_generation_budget(
                    target, MODELS[receiver], prompt,
                    store.config["provider_max_new_tokens"],
                )
                options = store.answer_kwargs(item, True)
                options.pop("fit_context", None)
                options["thinking_budget"] = fg_budget["effective_thought_tokens"]
                max_new_tokens = (fg_budget["effective_thought_tokens"]
                                  + fg_budget["closing_tokens"] + FG_ANSWER_TOKENS)
                receiver_started = time.perf_counter()
                try:
                    if fg_budget["effective_thought_tokens"] < 1:
                        raise ContextBudgetError(
                            "추가 풀이와 최종 답변 예약 공간을 함께 확보할 수 없습니다"
                        )
                    output = target.generate(
                        prompt,
                        max_new_tokens,
                        case_seed(seed, item["id"], receiver),
                        store.config["sampling"]["on"],
                        **options,
                    )
                except ContextBudgetError as error:
                    failed_at = time.perf_counter()
                    store.save(
                        identity,
                        {
                            **common,
                            "status": "invalid_source",
                            "donor_generation": donor,
                            "donor_trace_status": trace["status"],
                            "donor_prompt": prompt_source,
                            "prefix": prefix,
                            "free_generation_budget": fg_budget,
                            "evaluation": {
                                "correct": None if item["kind"] == "olympiad" else False
                            },
                            "reason": "receiver_context_limit",
                            "detail": str(error),
                            "online_end_to_end_seconds": None
                            if store.backend == "mock"
                            else failed_at - started,
                            "online_timing": None if store.backend == "mock" else {
                                "donor_request_seconds": donor_finished - started,
                                "handoff_processing_seconds": receiver_started - donor_finished,
                                "receiver_request_seconds": failed_at - receiver_started,
                                "solo_prompt_seconds": None,
                            },
                        },
                    )
                    continue
                finished = time.perf_counter()
                continuation = parse_continuation(
                    output["ids"], target.tokenizer, MODELS[receiver]
                )
                scored = {**output, "text": continuation["answer_text"],
                          "answer_raw_text": continuation.get("answer_raw_text", "")}
                bounded = output.get("bounded_thinking") or {}
                natural = bounded.get("termination") == "natural"
                extra = {
                    "free_generation_budget": fg_budget,
                    "continuation": {
                        "status": continuation["status"],
                        "tokens": len(continuation["ids"]),
                        "text": continuation["text"],
                        "termination": bounded.get("termination"),
                        "natural_close": natural,
                        # A cap is not a minimum: closing at once is valid.
                        "zero_additional_thought": not continuation["text"].strip(),
                    },
                }
                store.save(
                    identity,
                    {
                        **common,
                        **extra,
                        "status": "completed",
                        "receiver_thinking": True,
                        "prompt": prompt,
                        "prefix": prefix,
                        "donor_generation": donor,
                        "donor_prompt": prompt_source,
                        "donor_trace_status": trace["status"],
                        "generation": output,
                        "evaluation": fg_evaluation(scored, item, extra, store.strict),
                        "online_end_to_end_seconds": None
                        if store.backend == "mock"
                        else finished - started,
                        "online_timing": None if store.backend == "mock" else {
                            "donor_request_seconds": donor_finished - started,
                            "handoff_processing_seconds": receiver_started - donor_finished,
                            "receiver_request_seconds": finished - receiver_started,
                            "solo_prompt_seconds": None,
                        },
                        "gold_surface_match": exposure_flag(
                            prefix["text"], item["answer"], item["kind"]
                        ),
                        "exposure": exposure_audit(
                            prefix["text"], item["answer"], item["kind"]
                        ),
                        "human_trace_error": None,
                        "human_answer_exposure": None,
                    },
                )


STAGES = ("all", "solo", "handoff", "handoff_fg", "online", "online_fg")


def run(config_path, data_path, output, backend, stage, model=None, provider=None, receiver=None,
        *, both_directions=False, allow_legacy_boundary=False):
    config = validate_config(read_json(config_path))
    if backend not in ("mock", "transformers") or stage not in STAGES:
        raise ValueError("지원하지 않는 backend 또는 stage")
    policy = prefix_budget_policy(
        config, online=stage in ("online", "online_fg"),
        allow_legacy_boundary=allow_legacy_boundary,
    )
    if not policy["ready"]:
        raise ValueError(LEGACY_MESSAGE)
    if stage == "handoff_fg" and not config.get("receiver_free_generation"):
        raise ValueError("handoff_fg 단계에는 receiver_free_generation: true 설정이 필요합니다")
    if stage == "online_fg" and not config.get("receiver_free_generation"):
        raise ValueError("online_fg 단계에는 receiver_free_generation: true 설정이 필요합니다")
    pairs = ()
    if stage in ("online", "online_fg"):
        if both_directions:
            if model or provider or receiver or len(config["models"]) != 2:
                raise ValueError("--both-directions에는 설정에 두 모델만 필요합니다")
            first, second = config["models"]
            pairs = ((first, second), (second, first))
        elif model or not provider or not receiver or provider == receiver:
            raise ValueError("온라인에는 서로 다른 --provider/--receiver만 지정하세요")
        else:
            pairs = ((provider, receiver),)
        if not config["online_provider_budgets"]:
            raise ValueError("온라인 전달 예산이 비었습니다")
    elif provider or receiver or both_directions or (stage == "all" and model):
        raise ValueError("--provider/--receiver는 online 전용, --model은 solo/handoff 전용입니다")
    items = load_items(data_path)
    for item in items:
        if (
            item["dataset"] == "zebralogic" and item["kind"] == "choice"
            and not answer_value_valid(item["answer"], item)
        ):
            raise ValueError(
                f"ZebraLogic 문항 {item['id']}의 정답은 보기 글자여야 합니다. "
                "prepare --dataset zebralogic으로 문항 파일을 다시 만드세요"
            )
        if config.get("answer_policy") == "finite":
            answer_domain(item)  # Validate from task inputs before loading weights.
    if backend == "mock" and any(r["dataset"] != "synthetic" for r in items):
        raise ValueError(
            "모의 실행에는 합성 fixture만 사용합니다. 실제 평가 자료와 혼합하지 않습니다"
        )
    for key in [x for x in (model, provider, receiver) if x]:
        if key not in config["models"]:
            raise ValueError(f"설정에 없는 모델: {key}")
    with locked(output):
        metadata_path = Path(str(data_path) + ".meta.json")
        metadata = (
            read_json(metadata_path)
            if metadata_path.exists()
            else {"source": "local_file_without_manifest"}
        )
        if metadata.get("content_sha256") and metadata["content_sha256"] != digest(items):
            raise ValueError("자료 파일과 자료 manifest의 해시가 다릅니다")
        store = Store(output, config, items, backend, metadata)
        manifest = read_json(store.path / "manifest.json")
        if manifest.get("solo_reuse") or (store.path / "solo_reuse.json").exists():
            from .reuse import audit_solo_reuse

            records = {p.stem: read_json(p) for p in (store.path / "records").glob("*.json")}
            if audit_solo_reuse(store.path, manifest, records):
                raise ValueError("재사용한 단독 결과의 원본 검사가 실패했습니다. 새 생성 전에 중단합니다")
        store.event("stage_started", stage=stage, model=model, provider=provider, receiver=receiver,
                    prefix_budget_policy=policy)
        try:
            store.register_plan(pairs, online_free_generation=stage == "online_fg",
                                online_fg_only=stage == "online_fg")
            if stage in ("solo", "all"):
                offline_solos(store, [model] if model else None)
            if store.strict and stage in ("solo", "handoff", "handoff_fg", "all"):
                from .readiness import check_solo

                readiness = check_solo(output, allow_legacy_boundary=allow_legacy_boundary)
                if stage in ("handoff", "handoff_fg", "all") and not readiness["ready_for_handoff"]:
                    raise ValueError("solo 준비 검사 실패. solo_readiness.json을 확인하세요")
            if stage in ("handoff", "all"):
                offline_handoffs(store, [model] if model else None)
            if stage == "handoff_fg" or (stage == "all" and config.get("receiver_free_generation")):
                offline_handoffs(store, [model] if model else None, free_generation=True)
            if stage == "online":
                _run_online_pairs(store, pairs)
            if stage == "online_fg":
                _run_online_fg_pairs(store, pairs)
            from .audit import audit_run

            audit = audit_run(output, require_complete=False)
            if not audit["integrity_ok"]:
                raise ValueError("실행 기록 검수 실패. audit.json의 errors를 확인하세요")
            if audit["prefix_budget_ok"] is False and not policy["legacy_opt_in"]:
                raise ValueError("부분 풀이 토큰 상한 검사 실패. audit.json을 확인하세요")
        except BaseException as error:
            store.event("stage_failed", stage=stage, error_type=type(error).__name__, message=str(error))
            raise
        store.event("stage_completed", stage=stage, audit=str(store.path / "audit.json"))
    return {
        "output": str(output),
        "fingerprint": store.fingerprint,
        "backend": backend,
        "stage": stage,
        "prefix_budget_policy": policy,
    }


def doctor():
    info = runtime_info()
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        info["gpus"] = result.stdout.strip() if result.returncode == 0 else result.stderr.strip()
    except (OSError, subprocess.TimeoutExpired):
        info["gpus"] = "nvidia-smi 사용 불가"
    try:
        import torch

        info["cuda_available"] = torch.cuda.is_available()
        info["torch_cuda_version"] = torch.version.cuda
    except ImportError:
        info["cuda_available"] = False
    return info
