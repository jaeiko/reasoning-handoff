from __future__ import annotations

import contextlib
import dataclasses
from .locks import flock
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
    atomic_json,
    cut_trace,
    digest,
    evaluate_output,
    exposure_flag,
    make_prompt,
    parse_trace,
    question_prompt,
    read_json,
)
from .contracts import answer_domain, answer_value_valid
from .data import load_items
from .exposure import DETECTOR_VERSION, exposure_audit
from .plan import planned_cases
from .prefix_budget import LEGACY_MESSAGE, NoUsablePrefixError, prefix_budget_policy, validate_prefix_cut


RESIDENT = "two_models_resident"
SEQUENTIAL = "sequential_single_gpu"
ONLINE_EXECUTIONS = (RESIDENT, SEQUENTIAL)
SEQUENTIAL_TIMING = "sequential_single_gpu_one_resident_warm"
SEQUENTIAL_TIMING_SCOPE = ("donor_request + handoff_processing + receiver_request measured in separate "
                           "phases; model swaps, saved donor reads and journaling excluded")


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
        "source_failure_policy", "fit_context", "prefill_chunk_size", "online_execution",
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
    if config.get("online_execution", RESIDENT) not in ONLINE_EXECUTIONS:
        raise ValueError("online_execution은 " + " 또는 ".join(ONLINE_EXECUTIONS))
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

    def register_plan(self, pairs=()):
        path = self.path / "plan.json"
        previous = (
            read_json(path) if path.exists() else {"fingerprint": self.fingerprint, "cases": {}}
        )
        if previous["fingerprint"] != self.fingerprint:
            raise ValueError("실행 계획의 해시가 일치하지 않습니다")
        for provider, receiver in pairs or [(None, None)]:
            previous["cases"].update(planned_cases(self.config, self.items, provider, receiver))
        atomic_json(path, previous)


@contextlib.contextmanager
def locked(directory):
    path = Path(directory)
    path.mkdir(parents=True, exist_ok=True)
    with (path / ".lock").open("w") as lock:
        try:
            flock(lock, blocking=False)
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


def evaluation(output, item, thinking_off=True, strict=False):
    return evaluate_output(output, item, thinking_off, strict)


def solo_key(item, key, seed, thinking):
    return ["solo_on" if thinking else "solo_off", item["id"], key, seed]


def record_solo(store, model, key, item, seed, thinking):
    """One fresh request, shared by ordinary and paired prompt experiments."""
    identity = solo_key(item, key, seed, thinking)
    if store.get(identity):
        return store.get(identity)
    prompt_started = time.perf_counter()
    prompt = make_prompt(
        model.tokenizer, MODELS[key], store.question(item), thinking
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
                if store.strict:
                    cuts[str(ratio)]["exposure"] = exposure_audit(
                        cuts[str(ratio)]["text"], item["answer"], item["kind"]
                    )
            except NoUsablePrefixError as error:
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
            store.get(solo_key(item, key, seed, thinking))
            for item in store.items
            for seed in store.config["seeds"]
            for thinking in (True, False)
        ):
            continue
        model = initialize_model(store, key)
        try:
            for item in store.items:
                for seed in store.config["seeds"]:
                    for thinking in (True, False):
                        record_solo(store, model, key, item, seed, thinking)
        finally:
            model.close()


def offline_handoffs(store, selected=None):
    # 제공 모델의 가중치는 필요 없다. 저장된 원래 토큰 경계와 prefix를 재사용한다.
    tokenizers = {}
    for receiver in selected or store.config["models"]:
        planned = planned_cases(store.config, store.items).values()
        targets = [
            r
            for r in planned
            if r["receiver"] == receiver and r["condition"] in ("handoff", "self")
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
                            condition = "self" if provider == receiver else "handoff"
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
                                "receiver_thinking": False,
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
                            try:
                                output = model.generate(
                                    prompt,
                                    store.config["receiver_max_new_tokens"],
                                    case_seed(seed, item["id"], receiver),
                                    store.config["sampling"]["off"],
                                    **store.answer_kwargs(item, False),
                                )
                                receiver_request_seconds = time.perf_counter() - request_started
                            except ContextBudgetError as error:
                                if store.config.get("source_failure_policy") != "record":
                                    raise
                                store.save(identity, {
                                    **common,
                                    "status": "invalid_source",
                                    "evaluation": {
                                        "correct": None if item["kind"] == "olympiad" else False,
                                    },
                                    "reason": "receiver_context_limit",
                                    "detail": str(error),
                                    "handoff_processing_seconds": processing_seconds
                                    if store.backend != "mock" else None,
                                    "failed_receiver_request_seconds": time.perf_counter()
                                    - request_started if store.backend != "mock" else None,
                                })
                                continue
                            store.save(
                                identity,
                                {
                                    **common,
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
                                    "evaluation": evaluation(output, item, strict=store.strict),
                                    "gold_surface_match": exposure_flag(
                                        prefix, item["answer"], item["kind"]
                                    ),
                                    **({"exposure": exposure_audit(
                                        prefix, item["answer"], item["kind"]
                                    )} if store.strict else {}),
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
    if store.config.get("online_execution", RESIDENT) == SEQUENTIAL:
        _run_online_sequential(store, pending)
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


def _online_jobs(store, provider, receiver):
    for item in store.items:
        for seed in store.config["seeds"]:
            jobs = [("solo_on", None), ("solo_off", None)] + [
                ("handoff", n) for n in store.config["online_provider_budgets"]
            ]
            random.Random(case_seed(seed, item["id"], provider + receiver)).shuffle(jobs)
            for condition, budget in jobs:
                yield item, seed, condition, budget, ["online", condition, item["id"], provider, receiver, seed, budget]


def _online_common(item, seed, condition, budget, provider, receiver, regime):
    return {
        "item_id": item["id"],
        "dataset": item["dataset"],
        "condition": "online_" + condition,
        "provider": provider,
        "receiver": receiver,
        "seed": seed,
        "budget": budget,
        "timing_regime": regime,
        "initial_load_included": False,
    }


def _donor_half(store, item, seed, provider, budget, source):
    """Live donor generation up to the online budget, then the whole-trace cut."""
    prompt_source = make_prompt(source.tokenizer, MODELS[provider], store.question(item), True)
    donor = source.generate(
        prompt_source,
        budget,
        case_seed(seed, item["id"], provider),
        store.config["sampling"]["on"],
        stop_think=True,
    )
    donor_finished = time.perf_counter()
    trace = parse_trace(donor["ids"], source.tokenizer, MODELS[provider], prompt_source, allow_partial=True)
    try:
        prefix, reason = cut_trace(trace["ids"], source.tokenizer, 1.0, "token"), None
    except NoUsablePrefixError as error:
        prefix, reason = None, str(error)
    return {"prompt_source": prompt_source, "donor": donor, "trace_status": trace["status"],
            "prefix": prefix, "reason": reason, "donor_finished": donor_finished}


def _save_invalid_source(store, identity, common, item, half, end_to_end, timing):
    store.save(
        identity,
        {
            **common,
            "status": "invalid_source",
            "donor_generation": half["donor"],
            "donor_trace_status": half["trace_status"],
            "evaluation": {
                "correct": None if item["kind"] == "olympiad" else False
            },
            "donor_prompt": half["prompt_source"],
            "reason": half["reason"],
            "online_end_to_end_seconds": end_to_end,
            "online_timing": timing,
        },
    )


def _receiver_prompt(store, item, receiver, target, condition, prefix):
    if condition == "handoff":
        return make_prompt(target.tokenizer, MODELS[receiver], store.question(item), False, prefix["text"]), False
    thinking = condition == "solo_on"
    return make_prompt(target.tokenizer, MODELS[receiver], store.question(item), thinking), thinking


def _receiver_generate(store, item, seed, receiver, target, prompt, thinking):
    return target.generate(
        prompt,
        store.config["provider_max_new_tokens"]
        if thinking
        else store.config["receiver_max_new_tokens"],
        case_seed(seed, item["id"], receiver),
        store.config["sampling"]["on" if thinking else "off"],
        **store.answer_kwargs(item, thinking),
    )


def _save_online(store, identity, common, item, receiver, target, prompt, thinking, prefix,
                 donor, donor_prompt, donor_trace_status, output, end_to_end, timing):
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
            "donor_prompt": donor_prompt,
            "donor_trace_status": donor_trace_status,
            "generation": output,
            "evaluation": evaluation(scored_output, item, not thinking, store.strict),
            "online_end_to_end_seconds": end_to_end,
            "online_timing": timing,
            "gold_surface_match": exposure_flag(
                prefix["text"], item["answer"], item["kind"]
            )
            if prefix
            else None,
            **({"exposure": exposure_audit(
                prefix["text"], item["answer"], item["kind"]
            )} if prefix and store.strict else {}),
            "human_trace_error": None,
            "human_answer_exposure": None,
        },
    )


def online_pair(store, provider, receiver, source, target):
    mock = store.backend == "mock"
    for item, seed, condition, budget, identity in _online_jobs(store, provider, receiver):
        if store.get(identity):
            continue
        # Durable logging stays outside the measured request interval.
        store.event("request_started", key=identity)
        started = time.perf_counter()
        common = _online_common(item, seed, condition, budget, provider, receiver, "two_models_resident_warm")
        half = None
        if condition == "handoff":
            half = _donor_half(store, item, seed, provider, budget, source)
            if half["prefix"] is None:
                failed_at = time.perf_counter()
                _save_invalid_source(store, identity, common, item, half, None if mock else failed_at - started,
                                     None if mock else {
                                         "donor_request_seconds": half["donor_finished"] - started,
                                         "handoff_processing_seconds": failed_at - half["donor_finished"],
                                         "receiver_request_seconds": None,
                                         "solo_prompt_seconds": None,
                                     })
                continue
        prompt, thinking = _receiver_prompt(store, item, receiver, target, condition, half and half["prefix"])
        receiver_started = time.perf_counter()
        output = _receiver_generate(store, item, seed, receiver, target, prompt, thinking)
        finished = time.perf_counter()
        _save_online(
            store, identity, common, item, receiver, target, prompt, thinking,
            half["prefix"] if half else None, half and half["donor"], half and half["prompt_source"],
            half["trace_status"] if half else None, output,
            None if mock else finished - started,
            None if mock else {
                "donor_request_seconds": half["donor_finished"] - started if half else None,
                "handoff_processing_seconds": receiver_started - half["donor_finished"] if half else None,
                "receiver_request_seconds": finished - receiver_started,
                "solo_prompt_seconds": receiver_started - started if half is None else None,
            },
        )


def _run_online_sequential(store, pairs):
    """Single GPU: one resident model. Each model runs every online step it can serve, then swaps.

    A handoff's donor half runs while the provider is resident and is saved with its measured
    times; the receiver half runs later on the same saved tokens. Seeds and prompts are those
    of the resident mode, so generations are unchanged; only the time scope differs.
    """
    mock = store.backend == "mock"
    donors = store.path / "online_donors"

    def donor_path(identity):
        return donors / (digest(identity) + ".json")

    def saved_donor(identity):
        path = donor_path(identity)
        if not path.exists():
            return None
        row = read_json(path)
        if row.get("fingerprint") != store.fingerprint or row.get("key") != identity:
            raise ValueError("저장된 온라인 제공 풀이의 실행 해시 또는 키가 일치하지 않습니다")
        return row

    pending = [
        (provider, receiver, *job)
        for provider, receiver in pairs
        for job in _online_jobs(store, provider, receiver)
        if store.get(job[-1]) is None
    ]
    keys = list(dict.fromkeys(key for pair in pairs for key in pair))

    def role(job):
        provider, receiver, _, _, condition, _, identity = job
        return provider if condition == "handoff" and saved_donor(identity) is None else receiver

    current = role(pending[0]) if pending else None
    memory_path = store.path / "environment" / "online-memory-sequential.json"
    stalled = 0
    while pending:
        remaining, progressed, model = [], False, None
        try:
            for job in pending:
                provider, receiver, item, seed, condition, budget, identity = job
                if store.get(identity):
                    continue
                if role(job) != current:
                    remaining.append(job)
                    continue
                if model is None:
                    model = initialize_model(store, current, warmup=False)
                    warm_backend(model, current, store.config)
                    store.event("model_ready", model=current)
                    if not mock:
                        memory = read_json(memory_path) if memory_path.exists() else {"loads": []}
                        memory["loads"].append({"model": current, "at_utc": datetime.now(timezone.utc).isoformat(),
                                                "devices": cuda_memory_snapshot([store.config["devices"][current]])})
                        atomic_json(memory_path, memory)
                progressed = True
                common = _online_common(item, seed, condition, budget, provider, receiver, SEQUENTIAL_TIMING)
                if current == provider:
                    store.event("online_donor_started", key=identity)
                    started = time.perf_counter()
                    half = _donor_half(store, item, seed, provider, budget, model)
                    processed = time.perf_counter()
                    donor_seconds = half["donor_finished"] - started
                    if half["prefix"] is None:
                        _save_invalid_source(
                            store, identity, {**common, "online_timing_scope": SEQUENTIAL_TIMING_SCOPE}, item,
                            half, None if mock else processed - started, None if mock else {
                                "donor_request_seconds": donor_seconds,
                                "handoff_processing_seconds": processed - half["donor_finished"],
                                "receiver_request_seconds": None,
                                "solo_prompt_seconds": None,
                            })
                        continue
                    atomic_json(donor_path(identity), {
                        "key": identity,
                        "fingerprint": store.fingerprint,
                        "prompt_source": half["prompt_source"],
                        "donor": half["donor"],
                        "trace_status": half["trace_status"],
                        "prefix": half["prefix"],
                        "donor_request_seconds": None if mock else donor_seconds,
                        "donor_processing_seconds": None if mock else processed - half["donor_finished"],
                    })
                    remaining.append(job)  # The receiver half still has to run.
                    continue
                store.event("request_started", key=identity)
                started = time.perf_counter()
                half = saved_donor(identity) if condition == "handoff" else None
                prompt, thinking = _receiver_prompt(store, item, receiver, model, condition,
                                                    half and half["prefix"])
                receiver_started = time.perf_counter()
                output = _receiver_generate(store, item, seed, receiver, model, prompt, thinking)
                finished = time.perf_counter()
                timing = None if mock else {
                    "donor_request_seconds": half["donor_request_seconds"] if half else None,
                    "handoff_processing_seconds": half["donor_processing_seconds"] + receiver_started - started
                    if half else None,
                    "receiver_request_seconds": finished - receiver_started,
                    "solo_prompt_seconds": receiver_started - started if half is None else None,
                }
                _save_online(
                    store, identity, {**common, "online_timing_scope": SEQUENTIAL_TIMING_SCOPE}, item,
                    receiver, model, prompt, thinking, half["prefix"] if half else None,
                    half and half["donor"], half and half["prompt_source"],
                    half["trace_status"] if half else None, output,
                    None if mock else sum(v for v in timing.values() if v is not None), timing,
                )
        finally:
            if model is not None:
                model.close()
        pending = remaining
        stalled = 0 if progressed else stalled + 1
        if pending and stalled >= len(keys):
            raise ValueError("온라인 단계에서 더 진행할 수 없는 조건이 남았습니다")
        current = keys[(keys.index(current) + 1) % len(keys)]


def run(config_path, data_path, output, backend, stage, model=None, provider=None, receiver=None,
        *, both_directions=False, allow_legacy_boundary=False):
    config = validate_config(read_json(config_path))
    if backend not in ("mock", "transformers") or stage not in ("all", "solo", "handoff", "online"):
        raise ValueError("지원하지 않는 backend 또는 stage")
    policy = prefix_budget_policy(
        config, online=stage == "online", allow_legacy_boundary=allow_legacy_boundary,
    )
    if not policy["ready"]:
        raise ValueError(LEGACY_MESSAGE)
    pairs = ()
    if stage == "online":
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
            store.register_plan(pairs)
            if stage in ("solo", "all"):
                offline_solos(store, [model] if model else None)
            if store.strict and stage in ("solo", "handoff", "all"):
                from .readiness import check_solo

                readiness = check_solo(output, allow_legacy_boundary=allow_legacy_boundary)
                if stage in ("handoff", "all") and not readiness["ready_for_handoff"]:
                    raise ValueError("solo 준비 검사 실패. solo_readiness.json을 확인하세요")
            if stage in ("handoff", "all"):
                offline_handoffs(store, [model] if model else None)
            if stage == "online":
                _run_online_pairs(store, pairs)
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
