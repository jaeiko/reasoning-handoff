"""Protocol v4: fresh, matched offline controls and actual bounded handoffs.

Each run has its own manifest and records. The optional transition comparison
can reuse unchanged controls from a verified v4 release without editing it.
"""
from __future__ import annotations

import argparse
import contextlib
import dataclasses
import json
import math
import os
import random
import shutil
import signal
import subprocess
import sys
import time
import traceback
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

from .backend import ContextBudgetError, create_backend, text_stop_seen
from .aime25_inputs import CORRECTED_ITEMS_DIGEST, validate_source_metadata
from .contracts import FiniteAnswerGrammar, answer_domain, answer_value_valid
from .core import (MODELS, atomic_json, cut_trace, digest, evaluate_output,
                   find_sequence, make_prompt, parse_trace, question_prompt, read_json, validate_text)
from .data import load_items
from .evidence import EVIDENCE_CLOSE, EVIDENCE_OPEN, donor_question, evidence_packet
from .exposure import DETECTOR_VERSION, exposure_audit
from .prefix_budget import NoUsablePrefixError, PrefixIntegrityError
from .runner import case_seed, code_hash, locked, runtime_info
from . import aime_actionable, aime_core_handoff, verified_handoff, stage_domains


COUNTS = {"mmlupro": 70, "aime2025": 30, "zebralogic": 678}
INPUT_DIGESTS = {
    "mmlupro": "fd1fda5e4b2981838d64bf57de655fa0930389103b0923bdca9555ee2001e22a",
    "aime2025": CORRECTED_ITEMS_DIGEST,
    "zebralogic": "a985fb6bc6e93fdb26e3535bf6c5e4f968dd60236427eb6ca312f17b7d0bad25",
}
SAMPLING_KEYS = {"temperature", "top_p", "top_k", "presence_penalty"}
TRANSITION_MODES = ("tag_only", "stop_instruction")
AIME_STAGE_PROTOCOLS = {
    aime_actionable.PROTOCOL: aime_actionable,
    aime_core_handoff.PROTOCOL: aime_core_handoff,
    verified_handoff.PROTOCOL: verified_handoff,
}
CONTEXT_STAGE_PROTOCOLS = (aime_core_handoff, verified_handoff)
STOP_INSTRUCTION = (
    "Considering the limited time by the user, I have to give the solution based on the thinking directly now."
)
REFERENCE_RELEASES = {
    "1eae191b750431d80e925d233a45eb4b4a8b36d7": "00260d8737b49ff12c55d52d12bc755a89dd8bc31a31a1ca13af3f111e391ca0",
    "62eefa25f4adece10cec734aa02165f83a16458f": "d8d05b9fbe652185ac65962ff3df252d2df1958e73e2593118c6df34f5d77c8a",
}


class IntegrityError(ValueError):
    """Do not continue after a provenance, prompt, or accounting mismatch."""


class Unavailable(ValueError):
    """A predeclared, scored failure of a condition; other cases may continue."""


def now():
    return datetime.now(timezone.utc).isoformat()


def revision():
    return subprocess.check_output(
        ["git", "-C", str(Path(__file__).resolve().parents[2]), "rev-parse", "HEAD"],
        text=True,
    ).strip()


def sha(path):
    import hashlib
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def stage_protocol(config):
    return AIME_STAGE_PROTOCOLS.get(config.get("stage_protocol"), stage_domains)


def validate(config):
    protocol_name = config.get("stage_protocol")
    content_stop = (isinstance(protocol_name, str)
                    and stage_protocol(config) in CONTEXT_STAGE_PROTOCOLS)
    keys = {"schema_version", "models", "devices", "dtype", "boundary", "seeds", "sampling",
            "full_thinking_tokens", "answer_tokens", "receiver_budgets", "ratios",
            "short_ratio", "online_budgets", "online_short_source_budget",
            "prefill_chunk_size", "online_datasets"}
    if "stage_protocol" in config:
        if (not isinstance(config["stage_protocol"], str)
                or config["stage_protocol"] not in AIME_STAGE_PROTOCOLS or not config.get("stage_pilot")
                or not isinstance(config.get("online_datasets"), list)
                or len(config["online_datasets"]) != 1
                or config["online_datasets"][0] not in (
                    tuple(verified_handoff.DATASETS) if protocol_name == verified_handoff.PROTOCOL else ("aime2025",)
                )):
            raise ValueError("The actionable-hint protocol requires the AIME stage experiment")
        keys.add("stage_protocol")
    if "stage_provider" in config:
        if (config.get("stage_protocol") not in AIME_STAGE_PROTOCOLS
                or config["stage_provider"] not in ("qwen3_4b", "qwen3_8b")):
            raise ValueError("An explicit provider requires the Qwen3 AIME stage experiment")
        keys.add("stage_provider")
    if "stage_self_stop" in config:
        if protocol_name != verified_handoff.PROTOCOL or config["stage_self_stop"] is not True:
            raise ValueError("Self-stop is an opt-in control for verified pre-answer handoff")
        keys.add("stage_self_stop")
    transition_modes = {"transition_ab", "offline_b_only", "evidence_pilot", "stage_pilot"} & set(config)
    if (set(config) - transition_modes != keys or len(transition_modes) > 1
            or any(config[mode] is not True for mode in transition_modes)
            or type(config["schema_version"]) is not int or config["schema_version"] != 4):
        raise ValueError("v4 설정 키 또는 버전이 다릅니다")
    if config["models"] != ["qwen3_4b", "qwen3_8b"]:
        raise ValueError("이 프로토콜은 고정한 Qwen3 4B·8B 쌍 전용입니다")
    separate_devices = {"qwen3_4b": "cuda:0", "qwen3_8b": "cuda:1"}
    one_device = {"qwen3_4b": "cuda:0", "qwen3_8b": "cuda:0"}
    if (config["devices"] != separate_devices
            and not ((config.get("evidence_pilot") or config.get("stage_pilot")) and config["devices"] == one_device)):
        raise ValueError("기존 비교는 두 GPU, 중간 근거 비교는 한 GPU 또는 두 GPU 설정이 필요합니다")
    if (config["dtype"] != "bfloat16"
            and not (config.get("evidence_pilot") and config["dtype"] == "float16")):
        raise ValueError("bfloat16이 기본이며 중간 근거 비교에는 float16도 사용할 수 있습니다")
    if config["boundary"] != "sentence_budget":
        raise ValueError("전달량 상한을 지키는 sentence_budget 경계만 사용합니다")
    budgets = ("seeds", "receiver_budgets") if content_stop else (
        "seeds", "receiver_budgets", "online_budgets"
    )
    for key in budgets:
        values = config[key]
        if (not isinstance(values, list) or not values or len(values) != len(set(values))
                or any(type(v) is not int or not 0 <= v < 2**32 for v in values)):
            raise ValueError("중복 없는 음이 아닌 정수 목록이 필요합니다: " + key)
    if content_stop and (config["online_budgets"] != []
            or config["online_short_source_budget"] is not None
            or config["full_thinking_tokens"] is not None):
        raise ValueError("The content-stopped AIME run uses model context capacity only")
    if 0 not in config["receiver_budgets"] or 0 in config["online_budgets"]:
        raise ValueError("수신 예산에는 0이, 송신 예산에는 양수가 필요합니다")
    positive = ("answer_tokens", "prefill_chunk_size")
    if not content_stop:
        positive += ("full_thinking_tokens", "online_short_source_budget")
    for key in positive:
        if type(config[key]) is not int or config[key] < 1:
            raise ValueError("양의 정수 예산이 필요합니다: " + key)
    if not content_stop and config["online_short_source_budget"] not in config["online_budgets"]:
        raise ValueError("추가 풀이 비교의 송신 예산이 online_budgets에 없습니다")
    ratios = config["ratios"]
    if (not isinstance(ratios, list) or not ratios or len(set(ratios)) != len(ratios)
            or any(isinstance(v, bool) or not isinstance(v, (int, float))
                   or not math.isfinite(v) or not 0 < v <= 1 for v in ratios)
            or type(config["short_ratio"]) not in (int, float) or config["short_ratio"] not in ratios):
        raise ValueError("유효한 전달 비율과 그 안에 포함된 short_ratio가 필요합니다")
    params = config["sampling"]
    if (set(params) != SAMPLING_KEYS
            or any(type(v) not in (int, float) or not math.isfinite(v) for v in params.values())
            or params["temperature"] <= 0 or not 0 < params["top_p"] <= 1
            or type(params["top_k"]) is not int or params["top_k"] < 0):
        raise ValueError("공통 sampling 설정이 잘못되었습니다")
    online = config["online_datasets"]
    allowed = set(COUNTS)
    if config.get("stage_pilot"):
        allowed.update(stage_domains.COUNTS)
    if not isinstance(online, list) or len(set(online)) != len(online) or not set(online) <= allowed:
        raise ValueError("온라인 데이터셋 목록 오류")
    if config.get("evidence_pilot") or config.get("stage_pilot"):
        stage_names = {"mmlupro"} | (set(stage_domains.COUNTS) if config.get("stage_pilot") else set())
        if (len(online) != 1 or online[0] not in stage_names
                or len(config["online_budgets"]) != (0 if content_stop else 1)
                or config["receiver_budgets"] != [0]):
            raise ValueError("중간 근거 비교에는 단일 데이터셋과 하나의 풀이 상한, 수신 즉답이 필요합니다")
    return config


def think_prompt(tokenizer, spec, question, prefix=""):
    """Continue the SAME assistant thought, with a verified preserved prefix."""
    if spec.family != "qwen3":
        raise IntegrityError("v4 이어 풀기는 검증한 Qwen3 템플릿만 지원합니다")
    if prefix:
        validate_text(prefix)
    base = make_prompt(tokenizer, spec, question, False)
    suffix = "<think>\n\n</think>\n\n"
    if not base.endswith(suffix):
        raise IntegrityError("공식 Qwen3 템플릿 끝부분이 바뀌었습니다")
    return base[:-len(suffix)] + "<think>\n" + (prefix + "\n" if prefix else "")


def case(item, seed, kind, receiver, budget, provider=None, ratio=None, donor_budget=None):
    return {"item_id": item["id"], "dataset": item["dataset"], "seed": seed,
            "kind": kind, "receiver": receiver, "receiver_budget": budget,
            "provider": provider, "ratio": ratio, "donor_budget": donor_budget}


def baseline(item, seed, model):
    return case(item, seed, "solo", model, "full")


def transition_cases(cases, config):
    for condition in cases:
        kind, budget = condition["kind"], condition["receiver_budget"]
        if ((kind == "solo" and budget in (0, "full"))
                or (kind == "online_solo" and budget in config["online_budgets"])):
            yield condition
        elif kind in ("offline_trace", "online") and budget == 0:
            # Interleave and counterbalance the two prompts within an item/seed.
            modes = TRANSITION_MODES
            if int(digest(condition)[-1], 16) % 2:
                modes = modes[::-1]
            for mode in modes:
                yield {**condition, "answer_transition": mode}


def offline_b_cases(cases):
    for condition in cases:
        kind, budget = condition["kind"], condition["receiver_budget"]
        if kind == "solo" and budget == "full":
            yield condition
        elif kind == "offline_trace" and budget == 0:
            yield {**condition, "answer_transition": "stop_instruction"}


def receiver_prefix(condition, prefix):
    mode = condition.get("answer_transition")
    if "stage_cut" in condition:
        if mode != "stop_instruction" or condition["receiver_budget"] != 0:
            raise IntegrityError("단계 중단 실험은 전환 문장과 즉답이 필요합니다")
        return prefix.rstrip() + "\n\n" + STOP_INSTRUCTION if prefix else STOP_INSTRUCTION
    if mode is None:
        return prefix
    if (mode not in TRANSITION_MODES or condition["receiver_budget"] != 0
            or condition["kind"] not in ("offline_trace", "online") or not prefix):
        raise IntegrityError("전환 지시는 유효한 전달 풀이를 받은 즉답 조건에만 적용합니다")
    if mode == "tag_only":
        return prefix
    if prefix.endswith("\n\n"):
        separator = ""
    elif prefix.endswith("\n"):
        separator = "\n"
    else:
        separator = "\n\n"
    return prefix + separator + STOP_INSTRUCTION


def plan_cases(config, items):
    """Sources precede dependents; every seed includes the whole frozen cohort."""
    if config.get("stage_pilot"):
        protocol = stage_protocol(config)
        provider = config.get("stage_provider", "qwen3_4b")
        receiver = next(model for model in config["models"] if model != provider)
        content_stop = protocol in CONTEXT_STAGE_PROTOCOLS
        if content_stop:
            cap = aime_core_handoff.CONTEXT
            if config["online_datasets"] == ["aime2025"]:
                items = sorted(items, key=lambda item: int(item["id"].rsplit("/", 1)[-1]))
        else:
            cap, = config["online_budgets"]
        jobs = []
        for item in items:
            if [item["dataset"]] != config["online_datasets"]:
                raise ValueError("Stage item and dataset configuration differ")
            protocol.donor_prompt(item)
        qualification = []
        for seed in config["seeds"]:
            for index, item in enumerate(items):
                solo = case(item, seed, "online_solo", receiver, cap)
                direct = case(item, seed, "solo", receiver, 0)
                matched = [solo, {**direct, "stage_cut": "no_hint", "answer_transition": "stop_instruction"}]
                for boundary in protocol.STOPS:
                    c = case(item, seed, "online", receiver, 0, provider, donor_budget=cap)
                    matched.append({**c, "stage_cut": boundary, "answer_transition": "stop_instruction"})
                self_stop = []
                if config.get("stage_self_stop"):
                    c = case(item, seed, "online_self", receiver, 0, receiver, donor_budget=cap)
                    self_stop.append({**c, "stage_cut": verified_handoff.METHOD,
                                      "answer_transition": "stop_instruction"})
                if (protocol is verified_handoff and seed == config["seeds"][0]
                        and index < verified_handoff.FIRST_PAIRS):
                    qualification.extend(reversed(matched[1:]))
                    jobs.extend([solo, *self_stop])
                    continue
                matched.extend(self_stop)
                if content_stop and index == 0:
                    # Verify the actual handoff path and its direct control before the long solo run.
                    matched.reverse()
                else:
                    random.Random(case_seed(seed, item["id"], "stage_order")).shuffle(matched)
                jobs.extend(matched)
        return qualification + jobs
    if config.get("evidence_pilot"):
        if any(i["dataset"] != "mmlupro" or i["kind"] != "choice" for i in items):
            raise ValueError("중간 근거 파일럿은 MMLU-Pro 객관식 전용입니다")
        cap, = config["online_budgets"]
        jobs = []
        for seed in config["seeds"]:
            for item in items:
                matched = [case(item, seed, "online_solo", "qwen3_8b", cap)]
                matched += [case(item, seed, kind, "qwen3_8b", 0, "qwen3_4b", donor_budget=cap)
                            for kind in ("online", "online_evidence")]
                random.Random(case_seed(seed, item["id"], "online_evidence_order")).shuffle(matched)
                jobs.extend(matched)
        return jobs
    result = []
    models, budgets = config["models"], config["receiver_budgets"]
    datasets = list(dict.fromkeys(i["dataset"] for i in items))
    online_datasets = () if config.get("offline_b_only") else config["online_datasets"]
    for seed in config["seeds"]:
        for dataset in datasets:
            if dataset == "zebralogic":
                continue  # Larger development cohort follows the two main datasets.
            result.extend(offline_cases(config, [i for i in items if i["dataset"] == dataset], seed))
        for dataset in online_datasets:
            for item in [i for i in items if i["dataset"] == dataset]:
                jobs = []
                combinations = [(b, 0) for b in config["online_budgets"]]
                combinations += [(config["online_short_source_budget"], b) for b in budgets if b]
                matched = sorted({a + b for a, b in combinations})
                for model in models:
                    jobs += [case(item, seed, "online_solo", model, b) for b in matched]
                for provider in models:
                    for receiver in models:
                        kind = "online_self" if provider == receiver else "online"
                        jobs += [case(item, seed, kind, receiver, b, provider, donor_budget=a)
                                 for a, b in combinations]
                random.Random(case_seed(seed, item["id"], "online_order_v4")).shuffle(jobs)
                result.extend(jobs)
    for seed in config["seeds"]:
        result.extend(offline_cases(config, [i for i in items if i["dataset"] == "zebralogic"], seed))
    if config.get("transition_ab"):
        result = list(transition_cases(result, config))
    if config.get("offline_b_only"):
        result = list(offline_b_cases(result))
    if len({digest(c) for c in result}) != len(result):
        raise IntegrityError("중복 실험 조건")
    return result


def offline_cases(config, items, seed):
    result = []
    # Prior failures lead the complete cohort; no item is removed or retried.
    for item in sorted(items, key=lambda i: i["id"] not in ("mmlupro/validation/30", "aime2025/test/20")):
        sources, jobs = [], []
        for receiver in config["models"]:
            sources.append(baseline(item, seed, receiver))
            jobs += [case(item, seed, "solo", receiver, b) for b in config["receiver_budgets"]]
            for provider in config["models"]:
                if provider == receiver:
                    jobs += [case(item, seed, "offline_self", receiver, b, provider, config["short_ratio"])
                             for b in config["receiver_budgets"]]
                else:
                    jobs += [case(item, seed, "offline_trace", receiver, 0, provider, r)
                             for r in config["ratios"]]
                    jobs += [case(item, seed, "offline_trace", receiver, b, provider, config["short_ratio"])
                             for b in config["receiver_budgets"] if b]
                    jobs += [case(item, seed, "offline_answer", receiver, b, provider)
                             for b in config["receiver_budgets"]]
        rng = random.Random(case_seed(seed, item["id"], "offline_order_v4"))
        rng.shuffle(sources)
        rng.shuffle(jobs)
        result.extend(sources + jobs)
    return result


def reference_condition(condition):
    """Archived v4 direct-answer handoffs had no answer_transition key."""
    if condition.get("answer_transition") == "tag_only":
        return {k: v for k, v in condition.items() if k != "answer_transition"}
    return condition


def reference_controls(directory, config, cases, files, purpose, *, reuse_tag_only=False):
    """Freeze the verified hashes of the unchanged conditions before copying."""
    directory = Path(directory)
    plan = read_json(directory / "protocol.json")
    execution = read_json(directory / "execution.json")
    source_config = validate(read_json(directory / "config.json"))
    body = {k: v for k, v in plan.items() if k != "fingerprint"}
    source_revision = plan["code_revision"]
    expected_code = REFERENCE_RELEASES.get(source_revision)
    if purpose == "canary" and source_revision == revision():
        expected_code = code_hash()
    environment = execution["environment"]
    generation = {k: v for k, v in config.items() if k not in ("transition_ab", "seeds")}
    original_generation = {k: v for k, v in source_config.items() if k != "seeds"}
    if (plan["purpose"] != purpose or digest(body) != plan["fingerprint"]
            or expected_code is None or plan["code_digest"] != expected_code
            or execution["protocol"] != plan["fingerprint"] or execution["code_revision"] != source_revision
            or execution["code_digest"] != expected_code or plan["config_digest"] != digest(source_config)
            or generation != original_generation or not set(config["seeds"]) <= set(source_config["seeds"])
            or files.items() - plan["files"].items()
            or environment["models"] != {k: dataclasses.asdict(MODELS[k]) for k in config["models"]}
            or purpose == "research" and environment["backend"] != "transformers"):
        raise IntegrityError("기준선 참조 실행의 코드·입력·설정·모델 출처가 다릅니다")
    available = {digest(c) for c in plan["cases"]}
    journal = Journal(directory, plan, environment["backend"])
    records, tag_only_rows = {}, 0
    for condition in cases:
        is_tag_only = condition.get("answer_transition") == "tag_only"
        if condition["kind"] not in ("solo", "online_solo") and not (reuse_tag_only and is_tag_only):
            continue
        original_condition = reference_condition(condition)
        row = journal.get(original_condition) if digest(original_condition) in available else None
        if (row is None or row["backend"] != environment["backend"]
                or row["status"] not in ("completed", "quality_failure", "unavailable")
                or not row["cost"]["metrics_complete"] or row["cost"] != costs(row)):
            raise IntegrityError("보존된 기준선 기록이 없거나 검수에 실패했습니다: " + str(condition))
        records[digest(condition)] = row["record_digest"]
        tag_only_rows += is_tag_only
    return {"exposure_detector_version": plan.get("exposure_detector_version", 2),
            "protocol": plan["fingerprint"], "code_revision": source_revision, "code_digest": expected_code,
            "environment": environment, "records": records, "tag_only_rows": tag_only_rows}


def copy_reference_controls(source, output, plan):
    reference = plan["control_reference"]
    backend = reference["environment"]["backend"]
    original = Journal(source, {"fingerprint": reference["protocol"]}, backend)
    destination = Journal(output, plan, backend)
    for condition in plan["cases"]:
        key = digest(condition)
        if key not in reference["records"]:
            continue
        row = original.get(reference_condition(condition))
        if not row or row["record_digest"] != reference["records"][key]:
            raise IntegrityError("계획 고정 뒤 기존 기준선이 바뀌었습니다")
        if link := row.get("source_reference"):
            old_source_digest = reference["records"].get(digest(link["condition"]))
            copied_source = destination.get(link["condition"])
            if not copied_source or old_source_digest != link["record_digest"] or copied_source["cost"] != row["source_cost"]:
                raise IntegrityError("기존 태그만 조건의 송신 원기록과 새 기준선 참조가 일치하지 않습니다")
            row["source_reference"] = {**link, "record_digest": copied_source["record_digest"]}
        row.update(condition=condition, protocol=plan["fingerprint"])
        row.pop("record_digest")
        row["record_digest"] = digest(row)
        atomic_json(output / "records" / (key + ".json"), row)


def prepare(inputs, config_path, output, *, counts=None, session=None, purpose="research",
            datasets=None, transition_ab=False, reuse_controls=None, reuse_tag_only=False,
            offline_b_only=False):
    selected = list(COUNTS) if datasets is None else datasets
    extra_stage = purpose == "domain_stage"
    known = stage_domains.COUNTS if extra_stage else COUNTS
    if (not isinstance(selected, list) or not selected or len(set(selected)) != len(selected)
            or not set(selected) <= set(known)):
        raise ValueError("중복 없는 데이터셋 목록이 필요합니다")
    expected = {name: known[name] for name in selected}
    counts = expected if counts is None else counts
    if set(counts) != set(selected) or purpose not in ("research", "canary", "stage_study", "domain_stage"):
        raise ValueError("선택한 고정 입력과 실행 목적이 필요합니다")
    if purpose == "research" and counts != expected:
        raise ValueError("본 실험에는 선택한 데이터셋의 전체 개발 문항이 필요합니다")
    config = read_json(config_path)
    if transition_ab:
        config["transition_ab"] = True
    if offline_b_only:
        config["offline_b_only"] = True
    validate(config)
    if extra_stage and (not config.get("stage_pilot") or selected != config["online_datasets"]
                        or counts != expected or config["seeds"] != [17, 29, 43]):
        raise ValueError("Wrong frozen dataset, item count or seeds for the cross-dataset comparison")
    if purpose == "stage_study" and (not config.get("stage_pilot") or counts != {"mmlupro": 24}):
        raise ValueError("단계 비교 평가에는 고정한 MMLU-Pro 24문항이 필요합니다")
    if reuse_tag_only and (not config.get("transition_ab") or reuse_controls is None):
        raise ValueError("기존 태그만 조건을 재사용하려면 전환 비교와 참조 실행이 필요합니다")
    files = {f"inputs/{name}{suffix}": sha(Path(inputs) / (name + suffix))
             for name in counts for suffix in (".jsonl", ".jsonl.meta.json")}
    all_items, metadata = [], {}
    for name, count in counts.items():
        path = Path(inputs) / (name + ".jsonl")
        items, meta = load_items(path), read_json(str(path) + ".meta.json")
        if (len(items) != count or digest(items) != meta.get("content_sha256")
                or any(i["dataset"] != name for i in items)):
            raise IntegrityError("입력 개수·자료 해시·데이터셋이 맞지 않습니다: " + name)
        if extra_stage:
            stage_domains.verify_input(name, items, meta)
        if name == "zebralogic" and any(not i.get("puzzle_group_id") for i in items):
            raise IntegrityError("ZebraLogic 퍼즐 묶음 정보가 없습니다")
        if purpose == "research" and digest(items) != INPUT_DIGESTS[name]:
            raise IntegrityError("검증한 개발 문항 집합과 다릅니다: " + name)
        if purpose == "stage_study" and (meta.get("cohort") != "test" or
                any(not i["id"].startswith("mmlupro/test/") for i in items)):
            raise IntegrityError("단계 비교 평가의 test 분할이 다릅니다")
        if purpose == "research" and name == "aime2025":
            validate_source_metadata(meta.get("source", {}))
        all_items.extend(items)
        metadata[name] = meta
    if len({i["id"] for i in all_items}) != len(all_items):
        raise IntegrityError("데이터셋 사이에 문항 ID가 중복됩니다")
    for item in all_items:
        answer_domain(item)
        if not answer_value_valid(str(item["answer"]), item):
            raise IntegrityError("입력 정답 형식이 잘못되었습니다: " + item["id"])
    cases = plan_cases(config, all_items)
    reference = None
    if reuse_controls is not None:
        if not config.get("transition_ab"):
            raise ValueError("기존 기준선 재사용은 전환 문장 비교에만 허용합니다")
        reference = reference_controls(reuse_controls, config, cases, files, purpose,
                                       reuse_tag_only=reuse_tag_only)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    (output / "inputs").mkdir()
    for name in counts:
        for suffix in (".jsonl", ".jsonl.meta.json"):
            shutil.copy2(Path(inputs) / (name + suffix), output / "inputs" / (name + suffix))
    if any(sha(output / name) != checksum for name, checksum in files.items()):
        raise IntegrityError("실행 계획을 준비하는 동안 고정 입력이 바뀌었습니다")
    atomic_json(output / "config.json", config)
    plan = {"schema_version": 4, "exposure_detector_version": DETECTOR_VERSION, "created_at_utc": now(), "purpose": purpose,
            "code_revision": revision(), "code_digest": code_hash(), "session": session,
            "counts": counts, "metadata": metadata,
            "files": files,
            "config_digest": digest(config), "cases": cases,
            "source_results": "fresh_this_protocol_only", "automatic_retries": 0,
            "failure_denominator": "all_planned_item_seed_conditions",
            "thinking_cap_counts": "receiver_trace_tokens_excludes_closing;online_source_generation_includes_natural_closing",
            "timing_regime": "two_models_resident_warm_single_pass_bounded_thinking_and_answer",
            "full_thinking_limit_policy": "reserve_answer_space_mark_incomplete_as_quality_failure",
            "success_margin": None, "no_automatic_research_success_claim": True}
    if stage_protocol(config) is verified_handoff:
        plan["live_verification"] = {
            "model": None,
            "boundary": "first_verified_sentence_or_expression_before_final_answer",
            "cost": "symbolic_verification_wall_time_charged_no_model_tokens",
            "qualification_pairs": verified_handoff.FIRST_PAIRS,
        }
    if reference is not None:
        source_results = "verified_reference_controls_and_tag_only" if reuse_tag_only else "verified_reference_controls"
        plan.update(control_reference=reference, source_results=source_results)
    plan["fingerprint"] = digest(plan)
    if reference is not None:
        copy_reference_controls(reuse_controls, output, plan)
    atomic_json(output / "protocol.json", plan)
    return plan


def verify(directory):
    directory = Path(directory)
    plan = read_json(directory / "protocol.json")
    body = {k: v for k, v in plan.items() if k != "fingerprint"}
    if (digest(body) != plan.get("fingerprint") or plan["code_revision"] != revision()
            or plan["code_digest"] != code_hash()):
        raise IntegrityError("고정한 실행 계획 또는 실행 코드가 다릅니다")
    if plan["session"] and os.environ.get("BACKENDAI_SESSION_NAME") != plan["session"]:
        raise IntegrityError("지정한 GPU 세션이 아닙니다")
    config = validate(read_json(directory / "config.json"))
    if digest(config) != plan["config_digest"]:
        raise IntegrityError("고정 설정이 변경되었습니다")
    for name, expected in plan["files"].items():
        if sha(directory / name) != expected:
            raise IntegrityError("고정 입력이 변경되었습니다: " + name)
    items = [i for name in plan["counts"] for i in load_items(directory / "inputs" / (name + ".jsonl"))]
    if plan_cases(config, items) != plan["cases"]:
        raise IntegrityError("저장 계획과 다시 계산한 조건 목록이 다릅니다")
    return plan, config, items


class Journal:
    def __init__(self, directory, plan, backend):
        self.path, self.plan, self.backend = Path(directory), plan, backend
        self.active = None

    def event(self, event, **fields):
        value = {"at_utc": now(), "event": event, "pid": os.getpid(), **fields}
        path = self.path / "events.jsonl"
        with path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(value, ensure_ascii=False) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        print(json.dumps(value, ensure_ascii=False), flush=True)

    def get(self, condition):
        key = digest(condition)
        path = self.path / "records" / (key + ".json")
        reference = self.plan.get("control_reference", {})
        original_digest = reference.get("records", {}).get(key)
        if not path.exists():
            if original_digest is not None:
                raise IntegrityError("고정한 기존 기준선 기록이 없습니다: " + str(path))
            return None
        row = read_json(path)
        content = {k: v for k, v in row.items() if k != "record_digest"}
        if (row.get("condition") != condition or row.get("protocol") != self.plan["fingerprint"]
                or row.get("record_digest") != digest(content)):
            raise IntegrityError("결과 내용·조건·실행 해시가 일치하지 않습니다: " + str(path))
        if original_digest is not None:
            original = {**content, "protocol": reference["protocol"], "condition": reference_condition(condition)}
            if link := original.get("source_reference"):
                original["source_reference"] = {
                    **link, "record_digest": reference["records"].get(digest(link["condition"]))}
            if digest(original) != original_digest:
                raise IntegrityError("재사용한 원기록 해시가 다릅니다: " + str(path))
        return row

    def start(self, condition):
        if self.get(condition):
            raise IntegrityError("완료된 기록을 덮어쓸 수 없습니다")
        path = self.path / "attempts" / (digest(condition) + ".json")
        if path.exists():
            raise IntegrityError("정리하지 않은 이전 시도 기록이 있습니다")
        self.active = {"condition": condition, "protocol": self.plan["fingerprint"],
                       "backend": self.backend, "started_at_utc": now(), "status": "running",
                       "stages": [], "quality_flags": [], "observations": [], "pending_stage": None}
        self.checkpoint()
        self.event("case_started", condition=condition, code_digest=code_hash())

    def checkpoint(self):
        if self.active:
            atomic_json(self.path / "attempts" / (digest(self.active["condition"]) + ".json"), self.active)
            atomic_json(self.path / "heartbeat.json", {"at_utc": now(), "condition": self.active["condition"],
                        "pending_stage": self.active["pending_stage"]["name"] if self.active["pending_stage"] else None})

    def finish(self, status, **fields):
        row = {**self.active, **fields, "status": status, "finished_at_utc": now()}
        row.setdefault("evaluation", {"correct": False, "output_contract_valid": False})
        row["cost"] = costs(row)
        row["record_digest"] = digest(row)
        path = self.path / "records" / (digest(row["condition"]) + ".json")
        if path.exists():
            raise IntegrityError("완료 기록 덮어쓰기 거부")
        atomic_json(path, row)
        self.active = None
        self.event("case_saved", condition=row["condition"], status=status,
                   correct=row["evaluation"].get("correct"))
        return row

    def recover(self):
        allowed = {digest(c): c for c in self.plan["cases"]}
        for path in sorted((self.path / "attempts").glob("*.json")):
            if path.stem not in allowed:
                raise IntegrityError("계획에 없는 시도 기록")
            if self.get(allowed[path.stem]):
                continue
            attempt = read_json(path)
            if (attempt.get("condition") != allowed[path.stem]
                    or attempt.get("protocol") != self.plan["fingerprint"]):
                raise IntegrityError("중단된 시도의 출처가 다릅니다")
            self.active = attempt
            self.finish("interrupted", metrics_complete=False,
                        error={"type": "UncleanInterruption", "message": "이전 미완료 시도를 실패로 보존; 재시도하지 않음"})


def costs(row):
    stages = row.get("stages", [])
    generations = [s["generation"] for s in stages if "generation" in s]
    source = row.get("source_cost") or {}
    complete = row.get("metrics_complete", True) and row.get("pending_stage") is None
    elapsed = [s.get("request_seconds") for s in stages if "generation" in s]
    has_source = "source_reference" in row
    seconds = (sum(elapsed) + (source.get("request_seconds") or 0)
               if all(t is not None for t in elapsed) and row.get("backend") != "mock"
               and (not has_source or source.get("request_seconds") is not None) else None)
    wall = row.get("observed_wall_seconds")
    source_wall = source.get("observed_pipeline_seconds")
    result = {"input_tokens": sum(g["input_tokens"] for g in generations) + source.get("input_tokens", 0),
            "output_tokens": sum(g["output_tokens"] for g in generations) + source.get("output_tokens", 0),
            "request_seconds": seconds, "metrics_complete": complete and source.get("metrics_complete", True),
            "observed_pipeline_seconds": wall + (source_wall or 0)
            if wall is not None and (not has_source or source_wall is not None) else None,
            "offline_source_charged_in_full": has_source,
            "request_time_scope": "sum_backend_tokenization_prefill_decode_excludes_prompt_assembly_disk_grading_load",
            "wall_time_scope": "case_start_journal_to_before_final_save_includes_intermediate_journaling;offline_sums_source_and_receiver"}
    if verification := row.get("handoff_verification"):
        result["verification_input_tokens"] = 0
        result["verification_wall_seconds_included"] = (
            verification["wall_seconds"] if row["backend"] != "mock" else None
        )
    return result


def context_limit(model):
    if hasattr(model, "model"):
        config = getattr(model.model.config, "text_config", model.model.config)
        value = getattr(config, "max_position_embeddings", None)
    else:
        value = 40960
    if type(value) is not int or value < 1:
        raise IntegrityError("유한한 모델 문맥 한도를 확인할 수 없습니다")
    return value


def request(journal, model, prompt, budget, seed, config, stage, *, domain=None, stop_think=False,
            thinking_budget=None, stop_text=None, watch_thought=None):
    tokenizer = model.tokenizer
    n_input = len(tokenizer.encode(prompt, add_special_tokens=False))
    limit = context_limit(model)
    if budget < 1 or n_input + budget > limit:
        raise ContextBudgetError("입력과 예약 출력이 문맥 한도를 초과합니다")
    journal.active["pending_stage"] = {"name": stage, "prompt": prompt, "prompt_digest": digest(prompt),
                                       "budget": budget, "seed": seed, "model": model.spec.key,
                                       "sampling": config["sampling"], "input_tokens": n_input,
                                       "started_at_utc": now(), "thinking_budget": thinking_budget,
                                       "context_limit": limit}
    if stop_text is not None:
        journal.active["pending_stage"]["stop_text"] = stop_text
    journal.checkpoint()
    started = time.perf_counter()
    options = {"thinking_budget": thinking_budget} if thinking_budget is not None else {}
    if stop_text is not None:
        options["stop_text"] = stop_text
    if watch_thought is not None:
        options["watch_thought"] = watch_thought
    output = model.generate(prompt, budget, seed, config["sampling"], stop_think=stop_think,
                            answer_domain=domain, thinking=thinking_budget is not None, fit_context=False,
                            prefill_chunk_size=config["prefill_chunk_size"], **options)
    elapsed = time.perf_counter() - started
    if (type(output["input_tokens"]) is not int or type(output["output_tokens"]) is not int
            or output["input_tokens"] != n_input or output["output_tokens"] != len(output["ids"])
            or output["output_tokens"] > budget
            or tokenizer.decode(output["ids"], skip_special_tokens=False) != output["raw_text"]):
        raise IntegrityError("실제 생성 토큰·입력 길이·예산 또는 원문이 일치하지 않습니다")
    journal.active["stages"].append({**journal.active["pending_stage"], "generation": output,
                                     "request_seconds": elapsed if journal.backend != "mock" else None})
    journal.active["pending_stage"] = None
    journal.checkpoint()
    return output


def donor_context_budget(tokenizer, spec, limit, input_tokens, answer_tokens):
    close_reserve = len(tokenizer.encode("\n" + spec.closing + "\n\n", add_special_tokens=False)) + 8
    return limit - input_tokens - answer_tokens - close_reserve


def donor_prompt_for_stop(tokenizer, spec, question, prefix, stop_text, *, verified=False):
    if verified or stop_text == aime_core_handoff.MARKER:
        return make_prompt(tokenizer, spec, question, True)
    return think_prompt(tokenizer, spec, question, prefix)


def donor_trace(tokenizer, spec, prompt, ids, stop_text, *, verified=False):
    close_ids = tokenizer.encode(spec.closing, add_special_tokens=False)
    end = find_sequence(ids, close_ids)
    natural = end >= 0
    if natural and end + len(close_ids) != len(ids):
        raise IntegrityError("풀이 종료 뒤의 출력이 추론 중단 요청에 섞였습니다")
    if verified or stop_text == aime_core_handoff.MARKER:
        trace = parse_trace(ids, tokenizer, spec, prompt, allow_partial=True, allow_empty=True)
        if trace["status"] not in ("partial", "complete", "empty"):
            raise Unavailable("provider_thought_" + trace["status"])
        return trace["ids"], trace["text"], natural
    thought_ids = ids[:end] if natural else ids
    return thought_ids, tokenizer.decode(thought_ids, skip_special_tokens=False), natural


def thought(journal, model, item, seed, config, budget, prefix, stage, *, full=False,
            question=None, stop_text=None, watch_thought=None):
    tokenizer, spec = model.tokenizer, model.spec
    question = question if question is not None else question_prompt(item, 3)
    verified = watch_thought is not None
    prompt = donor_prompt_for_stop(tokenizer, spec, question, prefix, stop_text, verified=verified)
    n_input = len(tokenizer.encode(prompt, add_special_tokens=False))
    limit = context_limit(model)
    context_only = budget == aime_core_handoff.CONTEXT
    available = limit - n_input if context_only else donor_context_budget(
        tokenizer, spec, limit, n_input, config["answer_tokens"],
    )
    effective = available if context_only else min(budget, available) if full else budget
    if effective < 1 or effective > available:
        raise ContextBudgetError("풀이 예산과 최종 답변 예약 공간을 함께 확보할 수 없습니다")
    output = request(journal, model, prompt, effective, case_seed(seed, item["id"], spec.key),
                     config, stage, stop_think=True, stop_text=stop_text, watch_thought=watch_thought)
    ids, text, natural = donor_trace(tokenizer, spec, prompt, output["ids"], stop_text,
                                    verified=verified)
    if text.strip():
        try:
            validate_text(text)
        except ValueError as error:
            raise Unavailable("invalid_thought_control_marker: " + str(error)) from error
    if not text.strip():
        journal.active["quality_flags"].append(stage + ":empty_thought")
    evidence_stop = bool(output["finish_reason"] == "text_stop" and text_stop_seen(text, stop_text))
    verified_stop = output["finish_reason"] == "observer_stop"
    if not natural and not evidence_stop and not verified_stop and output["finish_reason"] != "length":
        raise Unavailable("풀이 닫기 전에 EOS 등으로 생성이 중단되었습니다")
    if full and not natural:
        journal.active["quality_flags"].append(stage + ":full_thinking_limit")
    result = {"ids": ids, "text": text, "natural_close": natural,
              "termination": "verification" if verified_stop else "natural" if natural else "evidence" if evidence_stop
              else "context_limit" if context_only else "full_limit" if full else "planned_budget",
              "requested_budget": budget, "effective_budget": effective,
              "generated_tokens": len(output["ids"]), "context_limit": context_limit(model),
              "prompt": prompt, "output": output}
    journal.active[stage] = result
    journal.checkpoint()
    return result


def solve(journal, model, item, seed, config, budget, prefix=""):
    """Reserve answer positions in the SAME generation, without another prefill."""
    thinking = budget != 0
    context_only = budget == aime_core_handoff.CONTEXT
    full = budget == "full" or context_only
    tokenizer, spec = model.tokenizer, model.spec
    domain = answer_domain(item)
    close_ids = tokenizer.encode(spec.closing, add_special_tokens=False)
    grammar = FiniteAnswerGrammar(tokenizer, domain, 0, close_ids, False)
    if config["answer_tokens"] < grammar.max_answer_tokens:
        raise IntegrityError("최종 답변 예약이 유효한 답 형식보다 작습니다")
    if thinking:
        prompt = think_prompt(tokenizer, spec, question_prompt(item, 3), prefix)
        available = (context_limit(model) - len(tokenizer.encode(prompt, add_special_tokens=False))
                     - config["answer_tokens"] - len(close_ids))
        requested = available if context_only else config["full_thinking_tokens"] if full else budget
        effective = min(requested, available) if full else requested
        if effective < 1 or effective > available:
            raise ContextBudgetError("추가 풀이와 최종 답변 예약 공간을 함께 확보할 수 없습니다")
        output = request(journal, model, prompt, effective + len(close_ids) + config["answer_tokens"],
                         case_seed(seed, item["id"], spec.key), config, "receiver_solve",
                         domain=domain, thinking_budget=effective)
        parsed = parse_trace(output["ids"], tokenizer, spec, spec.opening + "\n",
                             allow_partial=True, allow_empty=True)
        bounded = output["bounded_thinking"]
        if len(parsed["ids"]) > effective or bounded["trace_tokens"] > effective:
            raise IntegrityError("실제 추가 풀이가 예약한 상한을 초과했습니다")
        if parsed["status"] in ("complete", "empty") and bounded["trace_tokens"] != len(parsed["ids"]):
            raise IntegrityError("추가 풀이 길이와 원본 토큰 수가 일치하지 않습니다")
        if parsed["status"] not in ("complete", "empty"):
            journal.active["quality_flags"].append("receiver:invalid_or_unclosed_thought")
        if not parsed["text"].strip():
            if full and not prefix:
                journal.active["quality_flags"].append("source:empty_full_thought")
            else:
                # A cap is not a minimum. Zero added reasoning can be a valid
                # receiver decision, especially after a conclusive donor trace.
                journal.active["observations"].append("receiver:zero_additional_thought")
        natural = bounded["termination"] == "natural"
        if "\ufffd" in parsed["text"]:
            # A planned token cap can stop between the bytes of one character.
            # Those original IDs were valid model inputs; decoding the display
            # text does not justify rejecting an otherwise valid prediction.
            # Keep every generated token and its cost. Interior corruption or
            # malformed naturally completed/full-source text is still failure.
            planned_tail = (not full and bounded["forced_close"]
                            and bounded["termination"] == "budget"
                            and "\ufffd" not in parsed["text"].rstrip("\ufffd"))
            bucket = "observations" if planned_tail else "quality_flags"
            label = "planned_utf8_boundary" if planned_tail else "invalid_utf8_boundary"
            journal.active[bucket].append("receiver:" + label)
        if full and not natural:
            flag = "receiver:context_limit" if context_only else "receiver:full_thinking_limit"
            journal.active["quality_flags"].append(flag)
        trace = {**parsed, "natural_close": natural,
                 "termination": bounded["termination"], "requested_budget": requested,
                 "effective_budget": effective, "context_limit": context_limit(model)}
        journal.active["receiver_thought"] = trace
        scored = {**output, "answer_raw_text": parsed.get("answer_raw_text", ""),
                  "text": parsed.get("answer_text", "")}
    else:
        trace = None
        prompt = make_prompt(tokenizer, spec, question_prompt(item, 3), False,
                             prefix if prefix else None)
        output = request(journal, model, prompt, config["answer_tokens"],
                         case_seed(seed, item["id"], spec.key), config, "receiver_solve", domain=domain)
        scored = output
    evaluation = evaluate_output(scored, item, not thinking, True)
    journal.active["answer_evaluation"] = evaluation
    # Full reasoning that did not finish is a retained quality failure. The
    # separately generated prediction remains available for error analysis.
    if full and trace and not trace["natural_close"]:
        evaluation = {**evaluation, "correct": False, "full_reasoning_incomplete": True}
    if not evaluation["output_contract_valid"]:
        journal.active["quality_flags"].append("invalid_final_answer")
    return evaluation


def apply_source(journal, item, config, condition, tokenizers):
    source = journal.get(baseline(item, condition["seed"], condition["provider"]))
    if source is None:
        raise IntegrityError("같은 실행·문항·반복 번호의 새 송신 기준선이 없습니다")
    journal.active.update(source_reference={"condition": source["condition"],
                                            "record_digest": source["record_digest"]},
                          source_cost=source["cost"])
    journal.checkpoint()
    if condition["kind"] == "offline_answer":
        ev = source.get("answer_evaluation", {})
        if not ev.get("output_contract_valid"):
            raise Unavailable("송신 모델이 유효한 예측 답을 생성하지 못했습니다")
        predicted = ev["answer"]
        if not answer_value_valid(predicted, item):
            raise IntegrityError("송신 예측 답 형식 검수가 실패했습니다")
        # Only the donor's prediction, including incorrect predictions.
        prefix = "Previous model's predicted answer: " + predicted + "."
        journal.active["predicted_answer_transferred"] = predicted
        journal.active["source_quality_flags"] = source.get("quality_flags", [])
        return prefix
    trace = source.get("receiver_thought")
    if not trace or not trace["natural_close"] or not trace["text"].strip():
        raise Unavailable("송신 풀이가 비었거나 완결되지 않아 부분 풀이 조건을 실행할 수 없습니다")
    tokenizer = tokenizers[condition["provider"]]
    try:
        cut = cut_trace(trace["ids"], tokenizer, condition["ratio"], "sentence_budget")
    except PrefixIntegrityError as error:
        raise IntegrityError(str(error)) from error
    except NoUsablePrefixError as error:
        raise Unavailable("유효한 토큰 경계가 없음: " + str(error)) from error
    if (cut["tokens"] > math.floor(len(trace["ids"]) * condition["ratio"])
            or cut["token_ids"] != trace["ids"][:cut["tokens"]]
            or cut["text"] != tokenizer.decode(cut["token_ids"], skip_special_tokens=False)):
        raise IntegrityError("요청 전달량·원본 토큰 경계 검수가 실패했습니다")
    journal.active["prefix"] = cut
    return cut["text"]


def live_verifier(journal, provider, item):
    def record(verifier):
        journal.active["handoff_verification"] = {
            "reason": verifier.reason, "checks": verifier.checks,
            "wall_seconds": verifier.seconds, "certificates": verifier.events,
        }
        journal.checkpoint()

    verifier = verified_handoff.LiveVerifier(provider.tokenizer, provider.spec, item, record)
    record(verifier)
    return verifier


def execute(journal, condition, item, config, models):
    journal.start(condition)
    started = time.perf_counter()
    try:
        prefix = ""
        if config.get("stage_pilot") and condition["provider"]:
            protocol = stage_protocol(config)
            cut = condition["stage_cut"]
            model = models[condition["provider"]]
            verifier = (live_verifier(journal, model, item)
                        if protocol is verified_handoff else None)
            try:
                source = thought(journal, model, item, condition["seed"], config,
                                 condition["donor_budget"], protocol.OPEN, "donor_thought",
                                 question=protocol.donor_prompt(item), stop_text=protocol.STOPS[cut],
                                 watch_thought=verifier)
                if verifier is None:
                    prefix, disposition = protocol.packet(source["text"], cut, item,
                                                            source["termination"] == "evidence")
                else:
                    verifier.record(verifier)
                    prefix, disposition = protocol.packet(
                        verifier.selected, item, verifier.reason, source["text"],
                    )
            except Unavailable as error:
                disposition = "unusable_donor: " + str(error)
            journal.active["stage_disposition"] = disposition
            journal.active["used_no_hint_fallback"] = not bool(prefix)
            if not prefix:
                journal.active["observations"].append("stage:no_hint_fallback")
                # Score the fallback answer as deployed. The donor failure is retained separately.
                journal.active["quality_flags"] = [f for f in journal.active["quality_flags"]
                                                   if f != "donor_thought:empty_thought"]
        elif condition["kind"].startswith("offline_"):
            prefix = apply_source(journal, item, config, condition,
                                  {k: m.tokenizer for k, m in models.items()})
        elif condition["kind"] in ("online", "online_self", "online_evidence"):
            model = models[condition["provider"]]
            evidence_only = condition["kind"] == "online_evidence"
            pilot = config.get("evidence_pilot")
            source = thought(journal, model, item, condition["seed"], config,
                             condition["donor_budget"], EVIDENCE_OPEN if pilot else "", "donor_thought",
                             question=donor_question(item) if pilot else None,
                             stop_text=EVIDENCE_CLOSE if evidence_only else None)
            if not source["text"].strip():
                raise Unavailable("온라인 송신 풀이가 비었습니다")
            if evidence_only:
                if source["termination"] != "evidence":
                    raise Unavailable("송신 모델이 풀이를 멈추기 전 근거 블록을 닫지 않았습니다")
                packet = evidence_packet(source["text"], model.tokenizer)
                if packet is None:
                    raise Unavailable("근거 블록이 길이 또는 형식 검사에 실패했습니다")
                journal.active["evidence_packet"] = packet
                prefix = packet["text"]
            else:
                try:
                    cut = cut_trace(source["ids"], model.tokenizer, 1.0, "token")
                except PrefixIntegrityError as error:
                    raise IntegrityError(str(error)) from error
                except NoUsablePrefixError as error:
                    raise Unavailable("온라인 전달의 유효한 문자 경계가 없습니다: " + str(error)) from error
                journal.active["prefix"] = cut
                prefix = cut["text"]
        if prefix:
            journal.active["transferred_text"] = prefix
            journal.active["exposure"] = exposure_audit(prefix, item["answer"], item["kind"])
        evaluation = solve(journal, models[condition["receiver"]], item, condition["seed"],
                           config, condition["receiver_budget"], receiver_prefix(condition, prefix))
        journal.active["observed_wall_seconds"] = (time.perf_counter() - started
                                                   if journal.backend != "mock" else None)
        if journal.active["quality_flags"]:
            evaluation = {**evaluation, "correct": False, "quality_failure_counted_as_incorrect": True}
        return journal.finish("quality_failure" if journal.active["quality_flags"] else "completed",
                              evaluation=evaluation)
    except (Unavailable, ContextBudgetError) as error:
        journal.active["observed_wall_seconds"] = time.perf_counter() - started if journal.backend != "mock" else None
        return journal.finish("unavailable", error={"type": type(error).__name__, "message": str(error)})
    except BaseException as error:
        if journal.active is None:
            raise  # A completed record is durable even if its trailing event failed.
        journal.active["observed_wall_seconds"] = time.perf_counter() - started if journal.backend != "mock" else None
        journal.finish("interrupted" if isinstance(error, (KeyboardInterrupt, InterruptedError))
                       else "runtime_failure", metrics_complete=journal.active["pending_stage"] is None and not isinstance(error, IntegrityError),
                       error={"type": type(error).__name__, "message": str(error),
                              "traceback": traceback.format_exc()})
        raise


def audit_live_packet(row, stage, item, trace):
    verifier = row.get("handoff_verification", {})
    if (type(verifier.get("checks")) is not int or verifier["checks"] < 0
            or not 0 <= verifier.get("wall_seconds", -1)
            or len(verifier.get("certificates", ())) > 1):
        raise IntegrityError("Invalid live verification accounting")
    selected = ""
    for event in verifier.get("certificates", ()):
        at = event["trace_chars"]
        if not 0 < at <= len(trace) or event["donor_tokens"] != stage["generation"]["output_tokens"]:
            raise IntegrityError("Donor did not stop on the recorded certificate")
        prefix = trace[:at].strip()
        if event["prefix_digest"] != digest(prefix) or event["proof"] != verified_handoff.certificate(item, prefix):
            raise IntegrityError("Could not reproduce the calculation from the original prefix")
        selected = prefix
    reason = verifier["reason"]
    if bool(selected) != (reason == "ready") or (
            reason != "no_verified_boundary" and stage["generation"]["finish_reason"] != "observer_stop"):
        raise IntegrityError("The saved trace does not match its verified stop")
    return verified_handoff.packet(selected, item, reason, trace)


def audit(directory):
    plan, config, items = verify(directory)
    journal = Journal(directory, plan, "transformers")
    paths = list((Path(directory) / "records").glob("*.json"))
    allowed = {digest(c): c for c in plan["cases"]}
    reference_keys = plan.get("control_reference", {}).get("records", {}).keys()
    if reference_keys - {path.stem for path in paths}:
        raise IntegrityError("고정한 기존 기준선 기록 누락")
    errors, tokenizers = [], {}
    saved, statuses, flags, observations = 0, Counter(), Counter(), Counter()
    verified_b_receivers = Counter()
    stage_streams = defaultdict(dict)
    item_index = {i["id"]: i for i in items}
    def tokenizer(key, backend):
        if key not in tokenizers:
            if backend == "mock":
                from .backend import MockTokenizer
                tokenizers[key] = MockTokenizer()
            else:
                from transformers import AutoTokenizer
                spec = MODELS[key]
                tokenizers[key] = AutoTokenizer.from_pretrained(spec.repo, revision=spec.revision, trust_remote_code=False)
        return tokenizers[key]
    for path in paths:
        if path.stem not in allowed:
            raise IntegrityError("계획에 없는 결과 파일")
        row = journal.get(allowed[path.stem])
        saved += 1
        statuses.update([row["status"]])
        flags.update(row["quality_flags"])
        observations.update(row.get("observations", []))
        condition = row["condition"]
        item = item_index[condition["item_id"]]
        pilot = config.get("evidence_pilot")
        stage_pilot = config.get("stage_pilot")
        if (pilot or condition.get("answer_transition")) and (prefix := row.get("transferred_text")):
            origin = plan["control_reference"] if path.stem in reference_keys else plan
            if row.get("exposure") != exposure_audit(prefix, item["answer"], item["kind"],
                                                     version=origin.get("exposure_detector_version", 2)):
                errors.append([path.stem, "exposure_evidence"])
        for stage in row["stages"]:
            output = stage["generation"]
            tok = tokenizer(stage["model"], row["backend"])
            if (len(output["ids"]) != output["output_tokens"] or output["output_tokens"] > stage["budget"]
                    or stage["prompt_digest"] != digest(stage["prompt"])
                    or stage["sampling"] != config["sampling"]):
                errors.append([path.stem, "generation_accounting"])
            if (tok.decode(output["ids"], skip_special_tokens=False) != output["raw_text"]
                    or len(tok.encode(stage["prompt"], add_special_tokens=False)) != output["input_tokens"]
                    or stage["seed"] != case_seed(condition["seed"], item["id"], stage["model"])):
                errors.append([path.stem, "actual_tokens_or_seed"])
            spec = MODELS[stage["model"]]
            if stage["name"] == "donor_thought":
                expected_donor_budget = condition["donor_budget"]
                if expected_donor_budget == aime_core_handoff.CONTEXT:
                    expected_donor_budget = stage["context_limit"] - output["input_tokens"]
                if stage_pilot:
                    protocol = stage_protocol(config)
                    cut = condition["stage_cut"]
                    marker = protocol.STOPS[cut]
                    verified = protocol is verified_handoff
                    expected = donor_prompt_for_stop(tok, spec, protocol.donor_prompt(item),
                                                     protocol.OPEN, marker, verified=verified)
                    stage_streams[item["id"], condition["seed"], condition["provider"]][cut] = output["ids"]
                    if (stage.get("stop_text") != marker or stage["model"] != condition["provider"]
                            or stage["budget"] != expected_donor_budget):
                        errors.append([path.stem, "stage_donor_settings"])
                    if marker and (text_stop_seen(tok.decode(output["ids"][:-1], skip_special_tokens=False), marker)
                            or text_stop_seen(output["raw_text"], marker) != (output["finish_reason"] == "text_stop")):
                        errors.append([path.stem, "did_not_stop_on_first_complete_marker"])
                    if thought_row := row.get("donor_thought"):
                        try:
                            ids, trace, natural = donor_trace(tok, spec, expected, output["ids"], marker,
                                                              verified=verified)
                            if verified:
                                packet, reason = audit_live_packet(row, stage, item, trace)
                            else:
                                packet, reason = protocol.packet(
                                    trace, cut, item, output["finish_reason"] == "text_stop",
                                )
                        except (Unavailable, ValueError):
                            errors.append([path.stem, "stage_packet_or_fallback"])
                        else:
                            if (ids != thought_row["ids"] or trace != thought_row["text"]
                                    or natural != thought_row["natural_close"]
                                    or packet != row.get("transferred_text", "")
                                    or reason != row.get("stage_disposition")
                                    or bool(packet) == row.get("used_no_hint_fallback")):
                                errors.append([path.stem, "stage_packet_or_fallback"])
                    elif row["status"] == "completed" and (not row.get("used_no_hint_fallback")
                            or row.get("transferred_text") or not row.get("stage_disposition", "").startswith("unusable_donor:")):
                        errors.append([path.stem, "unlogged_donor_failure"])
                else:
                    expected = (think_prompt(tok, spec, donor_question(item), EVIDENCE_OPEN) if pilot
                                else think_prompt(tok, spec, question_prompt(item, 3)))
                if not stage_pilot and (pilot or condition.get("answer_transition")) and row.get("donor_thought"):
                    thought_ids = row["donor_thought"]["ids"]
                    close_ids = tok.encode(spec.closing, add_special_tokens=False)
                    close_at = find_sequence(output["ids"], close_ids)
                    expected_ids = output["ids"][:close_at] if close_at >= 0 else output["ids"]
                    if (thought_ids != expected_ids or stage["budget"] != expected_donor_budget
                            or row["donor_thought"]["natural_close"] != (close_at >= 0)):
                        errors.append([path.stem, "actual_online_donor_tokens"])
                if pilot:
                    stop = EVIDENCE_CLOSE if condition["kind"] == "online_evidence" else None
                    if (stage.get("stop_text") != stop or stage["model"] != condition["provider"]
                            or stage["budget"] != condition["donor_budget"]):
                        errors.append([path.stem, "planned_evidence_stop"])
                    if condition["kind"] == "online_evidence" and row.get("transferred_text"):
                        thought = row.get("donor_thought", {})
                        packet = evidence_packet(tok.decode(output["ids"], skip_special_tokens=False), tok)
                        if (output["finish_reason"] != "text_stop" or thought.get("termination") != "evidence"
                                or packet is None or packet != row.get("evidence_packet")
                                or packet["text"] != row["transferred_text"] or row.get("prefix")):
                            errors.append([path.stem, "actual_evidence_packet"])
            else:
                prefix = receiver_prefix(condition, row.get("transferred_text", ""))
                expected = (think_prompt(tok, spec, question_prompt(item, 3), prefix)
                            if condition["receiver_budget"] != 0 else
                            make_prompt(tok, spec, question_prompt(item, 3), False, prefix if prefix else None))
                if pilot and (stage["model"] != condition["receiver"]
                              or stage["thinking_budget"] != (condition["receiver_budget"] or None)
                              or (condition["provider"] is not None and not prefix)):
                    errors.append([path.stem, "planned_evidence_receiver"])
                expected_thinking = condition["receiver_budget"] or None
                if expected_thinking == aime_core_handoff.CONTEXT:
                    close = tok.encode(spec.closing, add_special_tokens=False)
                    room = stage["context_limit"] - output["input_tokens"]
                    expected_thinking = room - len(close) - config["answer_tokens"]
                    if (stage["budget"] != room
                            or output.get("bounded_thinking", {}).get("limit") != expected_thinking):
                        errors.append([path.stem, "receiver_context_capacity"])
                if stage_pilot and (stage["model"] != condition["receiver"]
                        or stage.get("thinking_budget") != expected_thinking
                        or (condition.get("stage_cut") and (not stage["prompt"].endswith(
                            STOP_INSTRUCTION + "\n</think>\n\n") or stage["prompt"].count(STOP_INSTRUCTION) != 1
                            or output.get("answer_constraint", {}).get("activation") != "immediate"))):
                    errors.append([path.stem, "receiver_did_not_answer_immediately_with_cue"])
            if expected != stage["prompt"]:
                errors.append([path.stem, "actual_prompt_reconstruction"])
            elif stage["name"] == "receiver_solve" and condition.get("answer_transition") == "stop_instruction":
                verified_b_receivers[condition["receiver"]] += 1
            if stage["name"] == "receiver_solve" and row.get("answer_evaluation") is not None:
                scored = dict(output)
                thinking = stage["thinking_budget"] is not None
                if thinking:
                    parsed = parse_trace(output["ids"], tok, spec, spec.opening + "\n",
                                         allow_partial=True, allow_empty=True)
                    scored.update(text=parsed.get("answer_text", ""),
                                  answer_raw_text=parsed.get("answer_raw_text", ""))
                    if row.get("receiver_thought", {}).get("ids") != parsed["ids"]:
                        errors.append([path.stem, "saved_trace_tokens"])
                expected_grade = evaluate_output(scored, item, not thinking, True)
                if expected_grade != row["answer_evaluation"]:
                    errors.append([path.stem, "independent_grading"])
                if row["status"] == "completed" and row["evaluation"] != expected_grade:
                    errors.append([path.stem, "completed_case_grading"])
                if row["status"] == "quality_failure" and row["evaluation"].get("correct") is not False:
                    errors.append([path.stem, "quality_failure_denominator"])
        if row["cost"] != costs(row):
            errors.append([path.stem, "pipeline_cost"])
        if (pilot or stage_pilot) and row["status"] in ("completed", "quality_failure"):
            stage_order = ["receiver_solve"] if condition["provider"] is None else ["donor_thought", "receiver_solve"]
            if [stage["name"] for stage in row["stages"]] != stage_order:
                errors.append([path.stem, "evidence_stage_order"])
        if row.get("prefix"):
            cut = row["prefix"]
            ratio = row["condition"]["ratio"] if row["condition"]["ratio"] is not None else 1.0
            if cut["tokens"] > math.floor(cut["full_tokens"] * ratio):
                errors.append([path.stem, "prefix_budget"])
            if condition["kind"] in ("online", "online_self"):
                original = row.get("donor_thought", {}).get("ids", [])
                tok = tokenizer(condition["provider"], row["backend"])
                if (cut["token_ids"] != original[:cut["tokens"]]
                        or cut["full_tokens"] != len(original)
                        or cut["text"] != tok.decode(cut["token_ids"], skip_special_tokens=False)
                        or cut["text"] != row.get("transferred_text")):
                    errors.append([path.stem, "online_source_prefix_tokens"])
        if reference := row.get("source_reference"):
            source = journal.get(reference["condition"])
            if (not source or source["record_digest"] != reference["record_digest"]
                    or reference["condition"] != baseline(item, condition["seed"], condition["provider"])
                    or source["condition"]["seed"] != row["condition"]["seed"]
                    or source["condition"]["item_id"] != row["condition"]["item_id"]
                    or row["source_cost"] != source["cost"]):
                errors.append([path.stem, "source_reference"])
            if row.get("prefix") and source:
                cut, trace = row["prefix"], source.get("receiver_thought", {})
                tok = tokenizer(condition["provider"], row["backend"])
                if (cut["token_ids"] != trace.get("ids", [])[:cut["tokens"]]
                        or cut["full_tokens"] != len(trace.get("ids", []))
                        or cut["text"] != tok.decode(cut["token_ids"], skip_special_tokens=False)
                        or cut["text"] != row.get("transferred_text")):
                    errors.append([path.stem, "original_source_prefix_tokens"])
            if row["condition"]["kind"] == "offline_answer" and "transferred_text" in row:
                predicted = source.get("answer_evaluation", {}).get("answer")
                if row["transferred_text"] != "Previous model's predicted answer: " + str(predicted) + ".":
                    errors.append([path.stem, "predicted_answer"])
        if prefix := row.get("transferred_text"):
            for stage in row["stages"]:
                if stage["name"].startswith("receiver_") and prefix not in stage["prompt"]:
                    errors.append([path.stem, "prefix_missing_in_actual_request"])
    for pair, streams in stage_streams.items():
        # Cuts for the same provider share the question, instructions and RNG seed.
        # An earlier endpoint must be the actual prefix of the other generation.
        baseline_ids = max(streams.values(), key=len)
        for label, ids in streams.items():
            if ids != baseline_ids[:len(ids)]:
                errors.append([list(pair), label, "different_generated_donor_prefix"])
    result = {"at_utc": now(), "integrity_ok": not errors, "errors": errors,
              "planned": len(allowed), "saved": saved, "missing": len(allowed) - saved,
              "complete": saved == len(allowed), "statuses": dict(statuses),
              "quality_flags": dict(flags), "observations": dict(observations),
              "scope": "saved_provenance_requests_budgets_costs_not_proof_of_research_success"}
    if config.get("offline_b_only") or config.get("stage_pilot"):
        result["stop_instruction_verified_requests_by_receiver"] = dict(verified_b_receivers)
    atomic_json(Path(directory) / "audit.json", result)
    return result


def compare_offline_b_to_solo(groups):
    by_group = {tuple(g["group"]): g for g in groups}
    paired = []
    fields = ("planned", "saved", "complete", "answer_correct", "answer_accuracy", "correct",
              "pipeline_success_rate", "statuses", "mean_total_tokens", "mean_request_seconds",
              "mean_observed_pipeline_seconds")
    for value in groups:
        dataset, kind, provider, receiver, _, ratio, _, _ = value["group"]
        if kind != "offline_trace":
            continue
        reference = by_group[(dataset, "solo", None, receiver, "full", None, None, None)]
        solo = {name: reference[name] for name in fields}
        handoff = {name: value[name] for name in fields}
        changes = {}
        for metric, scale in (("answer_accuracy", 100), ("pipeline_success_rate", 100),
                              ("mean_total_tokens", 1), ("mean_request_seconds", 1),
                              ("mean_observed_pipeline_seconds", 1)):
            a, b = solo[metric], handoff[metric]
            label = metric + "_percentage_points" if scale == 100 else metric
            changes[label] = (b - a) * scale if a is not None and b is not None else None
        paired.append({"dataset": dataset, "provider": provider, "receiver": receiver, "requested_ratio": ratio,
                       "recipient_solo_full": solo, "offline_b": handoff, "b_minus_solo": changes})
    return paired


def summarize(directory):
    result = audit(directory)
    plan, config, items = verify(directory)
    journal = Journal(directory, plan, "transformers")
    groups = defaultdict(list)
    expected_questions = defaultdict(set)
    planned = Counter()
    def group(c):
        key = (c["dataset"], c["kind"], c["provider"], c["receiver"], c["receiver_budget"], c["ratio"], c["donor_budget"])
        if config.get("stage_pilot"):
            return (*key, c.get("stage_cut", "solo_capped"))
        return (*key, c.get("answer_transition")) if config.get("transition_ab") or config.get("offline_b_only") else key
    for c in plan["cases"]:
        planned[group(c)] += 1
        expected_questions[group(c), c["seed"]].add(c["item_id"])
        if row := journal.get(c):
            # Raw prompts and long ID arrays stay on disk. Keeping 83,088 full
            # records would make the final report compete with model memory.
            groups[group(c)].append({
                "condition": row["condition"], "status": row["status"],
                "evaluation": {"correct": row["evaluation"].get("correct")},
                "answer_evaluation": {"correct": row.get("answer_evaluation", {}).get("correct")},
                "observations": row.get("observations", []),
                "cost": {k: row["cost"][k] for k in ("metrics_complete", "input_tokens", "output_tokens",
                                                      "request_seconds", "observed_pipeline_seconds")},
            })
    values = []
    for key, n in planned.items():
        rows = groups[key]
        eligible = [r for r in rows if r["cost"]["metrics_complete"]]
        timed = [r for r in eligible if r["cost"]["request_seconds"] is not None]
        wall_timed = [r for r in eligible if r["cost"]["observed_pipeline_seconds"] is not None]
        complete = len(rows) == n
        values.append({"group": list(key), "planned": n, "saved": len(rows), "complete": complete,
                       "n_questions": len(expected_questions[key, config["seeds"][0]]),
                       "planned_seeds": config["seeds"],
                       "correct": sum(r["evaluation"].get("correct") is True for r in rows),
                       "pipeline_success_rate": sum(r["evaluation"].get("correct") is True for r in rows) / n if complete else None,
                       "answer_correct": sum(r.get("answer_evaluation", {}).get("correct") is True for r in rows),
                       "answer_accuracy": sum(r.get("answer_evaluation", {}).get("correct") is True for r in rows) / n if complete else None,
                       "statuses": dict(Counter(r["status"] for r in rows)),
                       "observations": dict(Counter(f for r in rows for f in r.get("observations", []))),
                       "cost_complete_n": len(eligible), "timed_n": len(timed),
                       "mean_total_tokens": sum(r["cost"]["input_tokens"] + r["cost"]["output_tokens"] for r in eligible) / n
                       if complete and len(eligible) == n else None,
                       "mean_request_seconds": sum(r["cost"]["request_seconds"] for r in timed) / n
                       if complete and len(timed) == n else None,
                       "wall_timed_n": len(wall_timed),
                       "mean_observed_pipeline_seconds": sum(r["cost"]["observed_pipeline_seconds"] for r in wall_timed) / n
                       if complete and len(wall_timed) == n else None,
                       "seeds_saved": sorted({r["condition"]["seed"] for r in rows}),
                       "per_seed": [{"seed": seed, "planned_questions": len(expected_questions[key, seed]),
                                     "saved": sum(r["condition"]["seed"] == seed for r in rows),
                                     "answer_correct": sum(r["condition"]["seed"] == seed and r.get("answer_evaluation", {}).get("correct") is True for r in rows),
                                     "pipeline_correct": sum(r["condition"]["seed"] == seed and r["evaluation"].get("correct") is True for r in rows)}
                                    for seed in config["seeds"]]})
    report = {**result, "groups": values, "accuracy_margin": None, "purpose": plan["purpose"],
              "metric_definitions": {"answer_accuracy": "correct model answers / all planned item-seed cases",
                                     "pipeline_success_rate": "correct answers with valid complete protocol / all planned cases; quality failures count as incorrect"},
              "repeated_seeds_are_not_independent_questions": True,
              "cost_scope": "all_donor_and_receiver_input_output_tokens_single_pass_per_solver",
              "no_automatic_research_success_claim": True}
    if reference := plan.get("control_reference"):
        tag_only_rows = reference.get("tag_only_rows", 0)
        report["reused_controls"] = {"rows": len(reference["records"]) - tag_only_rows, "code_revision": reference["code_revision"],
                                     "protocol": reference["protocol"], "time_origin": "recorded_in_reference_run"}
        report["reused_tag_only"] = {"rows": tag_only_rows, "code_revision": reference["code_revision"],
                                    "time_origin": "recorded_in_reference_run"}
    if config.get("offline_b_only") and result["integrity_ok"]:
        report["b_vs_solo"] = compare_offline_b_to_solo(values)
    atomic_json(Path(directory) / "summary.json", report)
    return report


def monitor(process, directory, *, timeout=7200, interval=2, grace=30):
    """Watch only this launched child; never kill by a shared process-name pattern."""
    directory = Path(directory)
    last_activity, previous = time.monotonic(), None
    try:
        while process.poll() is None:
            markers = tuple((p.stat().st_mtime_ns, p.stat().st_size) if p.exists() else None
                            for p in (directory / "heartbeat.json", directory / "diagnostics/heartbeat.json"))
            if markers != previous:
                last_activity, previous = time.monotonic(), markers
            if time.monotonic() - last_activity > timeout:
                raise TimeoutError("단계 상태가 2시간 동안 바뀌지 않았습니다. 시도 원문을 보존하고 중단합니다")
            time.sleep(interval)
        return process.wait()
    except BaseException:
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=grace)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
        raise


def supervise(directory, *, resume=False):
    directory = Path(directory).resolve()
    plan, _, _ = verify(directory)
    with locked(directory / ".supervisor"):
        argv = [sys.executable, "-m", "handoff.controlled", "run", str(directory)]
        if resume:
            argv.append("--resume")
        log = directory / ("worker-" + str(time.time_ns()) + ".log")
        def interrupted(signum, frame):
            raise InterruptedError("감독 실행 중단 요청")
        previous = signal.signal(signal.SIGTERM, interrupted)
        proc = None
        try:
            with log.open("x") as handle:
                proc = subprocess.Popen(argv, stdout=handle, stderr=subprocess.STDOUT, start_new_session=True)
                atomic_json(directory / "supervisor_status.json", {"at_utc": now(), "status": "running",
                            "pid": os.getpid(), "worker_pid": proc.pid, "protocol": plan["fingerprint"],
                            "code_revision": revision(), "code_digest": code_hash(), "worker_log": str(log),
                            "stage_timeout_seconds": 7200, "automatic_retry": False})
                code = monitor(proc, directory)
            atomic_json(directory / "supervisor_status.json", {"at_utc": now(), "status": "complete" if code == 0 else "failed",
                        "worker_exit_code": code, "worker_log": str(log), "automatic_retry": False})
            if code:
                raise RuntimeError("작업 실행기가 오류로 종료했습니다: " + str(code))
        except BaseException as error:
            if proc is not None and proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
            atomic_json(directory / "supervisor_status.json", {"at_utc": now(), "status": "stopped_on_error",
                        "error_type": type(error).__name__, "error": str(error), "saved_records_preserved": True,
                        "automatic_retry": False})
            raise
        finally:
            signal.signal(signal.SIGTERM, previous)


def long_probe_prompt(tokenizer, spec, item, limit, answer_tokens):
    """Calibrate the whole repeated prompt; BPE counts are not additive."""
    target = limit - answer_tokens - 32
    unit = "A condition constrains another condition. "
    def measured(repetitions):
        prompt = make_prompt(tokenizer, spec, question_prompt(item, 3), False, unit * repetitions)
        return prompt, len(tokenizer.encode(prompt, add_special_tokens=False))
    low, high = 0, max(1, target // len(tokenizer.encode(unit, add_special_tokens=False)))
    for _ in range(32):
        if measured(high)[1] > target:
            break
        low, high = high, high * 2
    else:
        raise IntegrityError("긴 입력 토큰 길이의 상한을 찾지 못했습니다")
    while low + 1 < high:
        middle = (low + high) // 2
        if measured(middle)[1] <= target:
            low = middle
        else:
            high = middle
    prompt, size = measured(low)
    if not 0.9 * limit <= size <= target:
        raise IntegrityError("긴 입력 진단의 실제 토큰 길이가 예약 범위에 없습니다")
    return prompt


def hardware_probes(directory, plan, config, models, backend, items=()):
    """Actual short continuation and near-context prefill; never scored as research."""
    journal = Journal(Path(directory) / "diagnostics", {"fingerprint": digest([plan["fingerprint"], "probes-v1"])}, backend)
    journal.path.mkdir(exist_ok=True)
    item = {"id": "diagnostic/prefix-and-context", "dataset": "synthetic", "kind": "choice",
            "question": "Which option is a letter?\n(A) A\n(B) B", "answer": "A"}
    for key, model in models.items():
        probes = ("continuation_probe",) if config.get("evidence_pilot") or config.get("stage_pilot") else (
            "continuation_probe", "near_context_prefill_probe"
        )
        for kind in probes:
            condition = case(item, 0, kind, key, 128 if kind == "continuation_probe" else 0)
            if row := journal.get(condition):
                if row["status"] != "completed":
                    raise IntegrityError("이전 하드웨어 진단 실패를 자동 재시도하지 않습니다")
                continue
            journal.start(condition)
            try:
                if kind == "continuation_probe":
                    prefix = "Keep this exact previous reasoning prefix. Both options contain letters."
                    evaluation = solve(journal, model, item, 0, config, 128, prefix)
                    if any(prefix not in s["prompt"] for s in journal.active["stages"]):
                        raise IntegrityError("진단에서 추가 풀이 입력의 전달문이 사라졌습니다")
                else:
                    prompt = long_probe_prompt(model.tokenizer, model.spec, item,
                                               context_limit(model), config["answer_tokens"])
                    output = request(journal, model, prompt, config["answer_tokens"], 0, config,
                                     "near_context_answer", domain=answer_domain(item))
                    evaluation = evaluate_output(output, item, True, True)
                if not evaluation["output_contract_valid"]:
                    raise IntegrityError("실제 GPU 진단에서 답 형식을 완성하지 못했습니다")
                journal.finish("completed", evaluation=evaluation, diagnostic_only=True,
                               interpretation="입력·종료·메모리 진단이며 정확도 실험 결과가 아님")
            except BaseException as error:
                if journal.active is not None:
                    journal.finish("runtime_failure", metrics_complete=journal.active["pending_stage"] is None,
                                   error={"type": type(error).__name__, "message": str(error)})
                raise
    # Inspect actual corrected questions in real model calls before research.
    # Their predictions are diagnostic only, never added to research accuracy.
    repaired_ids = {"aime2025/test/18", "aime2025/test/19", "aime2025/test/27"}
    for item in (i for i in items if i["id"] in repaired_ids):
        if any(ord(char) < 32 for char in item["question"]):
            raise IntegrityError("복원한 실제 문항 진단에 제어 문자가 남았습니다")
        for key, model in models.items():
            condition = case(item, 0, "repaired_input_probe", key, 128)
            if row := journal.get(condition):
                if row["status"] != "completed":
                    raise IntegrityError("이전 실제 문항 진단 실패를 자동 재시도하지 않습니다")
                continue
            journal.start(condition)
            try:
                evaluation = solve(journal, model, item, 0, config, 128)
                if (not evaluation["output_contract_valid"]
                        or any(item["question"] not in stage["prompt"] for stage in journal.active["stages"])):
                    raise IntegrityError("실제 문항 진단의 입력·답 형식이 다릅니다")
                journal.finish("completed", evaluation=evaluation, diagnostic_only=True,
                               input_question_digest=digest(item["question"]),
                               interpretation="수정 입력의 실제 모델 전달 확인; 정답률 비교에서 제외")
            except BaseException as error:
                if journal.active is not None:
                    journal.finish("runtime_failure", metrics_complete=journal.active["pending_stage"] is None,
                                   error={"type": type(error).__name__, "message": str(error)})
                raise


def monitor_live_handoff(directory, row, monitor):
    condition = row["condition"]
    if condition.get("stage_cut") != verified_handoff.METHOD or condition.get("kind") == "online_self":
        return
    received = bool(row.get("transferred_text"))
    monitor["attempted"] += 1
    monitor["delivered"] += received
    monitor["consecutive_without_transfer"] = 0 if received else monitor["consecutive_without_transfer"] + 1
    monitor.update(at=now(), condition=row["condition"], record=row["record_digest"],
                   last_outcome=row.get("stage_disposition"))
    atomic_json(directory / "handoff-verification-progress.json", monitor)


def verify_model_environment(path, metadata):
    if not path.exists():
        atomic_json(path, metadata)
        return
    stored = read_json(path)
    # Keep the first load measurement. Only inference settings have to match on resume.
    observed = dict(metadata)
    stored.pop("load_seconds", None)
    observed.pop("load_seconds", None)
    if stored != observed:
        raise IntegrityError("실제 적재 모델 정보가 달라졌습니다: " + str(path))


def run(directory, backend="transformers", *, resume=False, max_cases=None):
    directory = Path(directory).resolve()
    plan, config, items = verify(directory)
    if backend not in ("mock", "transformers"):
        raise ValueError("지원하지 않는 실행기")
    if backend == "mock" and plan["purpose"] != "canary":
        raise ValueError("모의 실행은 진단 전용이며 연구 결과와 혼합할 수 없습니다")
    if max_cases is not None and (type(max_cases) is not int or max_cases < 1):
        raise ValueError("max_cases는 양의 정수")
    journal, models = Journal(directory, plan, backend), {}
    with locked(directory):
        execution = directory / "execution.json"
        if execution.exists() and not resume:
            raise ValueError("기존 실행은 --resume을 명시해야 하며 실패를 재시도하지 않습니다")
        environment = {"backend": backend, "runtime": runtime_info(),
                       "models": {k: dataclasses.asdict(MODELS[k]) for k in config["models"]}}
        if "control_reference" in plan and environment != plan["control_reference"]["environment"]:
            raise IntegrityError("기존 기준선과 새 요청의 모델·실행 환경이 다릅니다")
        if execution.exists():
            original = read_json(execution)
            if original["environment"] != environment or original["protocol"] != plan["fingerprint"]:
                raise IntegrityError("재개 환경·코드·설정이 기존 실행과 다릅니다")
        else:
            atomic_json(execution, {"started_at_utc": now(), "protocol": plan["fingerprint"],
                                   "pid": os.getpid(), "environment": environment,
                                   "code_revision": revision(), "code_digest": code_hash()})
        if backend == "transformers":
            apps = subprocess.check_output(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"], text=True).strip()
            if apps:
                raise RuntimeError("다른 GPU 작업이 남아 있어 시작하지 않습니다: " + apps)
        if resume:
            journal.recover()
        checked = audit(directory)
        if not checked["integrity_ok"]:
            raise IntegrityError("기존 기록 검수가 실패했습니다")
        def interrupted(signum, frame):
            raise InterruptedError("실행 중단 요청 " + str(signum))
        previous = signal.signal(signal.SIGTERM, interrupted)
        try:
            for key in config["models"]:
                journal.event("model_loading", model=key, revision=MODELS[key].revision)
                model = create_backend(backend, MODELS[key], config["devices"][key], config["dtype"])
                models[key] = model
                path = directory / "environment" / (key + ".json")
                verify_model_environment(path, model.metadata)
                warm = make_prompt(model.tokenizer, model.spec, "Return <answer>A</answer>.", False)
                model.generate(warm, config["answer_tokens"], 0, config["sampling"],
                               answer_domain={"kind": "choice", "labels": ["A"]})
                journal.event("model_ready", model=key, code_digest=code_hash())
            index = {i["id"]: i for i in items}
            hardware_probes(directory, plan, config, models, backend, items)
            journal.event("hardware_probes_passed", code_revision=revision(), code_digest=code_hash())
            done = 0
            monitor = {"attempted": 0, "delivered": 0, "consecutive_without_transfer": 0}
            for condition in plan["cases"]:
                if existing := journal.get(condition):
                    if stage_protocol(config) is verified_handoff:
                        monitor_live_handoff(directory, existing, monitor)
                    continue
                if shutil.disk_usage(directory).free < 512 * 1024**2:
                    raise OSError("결과 보존 공간이 512 MiB 미만이므로 다음 문항 전에 중단합니다")
                row = execute(journal, condition, index[condition["item_id"]], config, models)
                if stage_protocol(config) is verified_handoff:
                    monitor_live_handoff(directory, row, monitor)
                done += 1
                if done % 50 == 0:
                    atomic_json(directory / "progress.json", {"at_utc": now(), "last_condition": condition,
                                "saved": len(list((directory / "records").glob("*.json"))), "planned": len(plan["cases"]),
                                "code_revision": revision(), "code_digest": code_hash()})
                if max_cases is not None and done >= max_cases:
                    break
            report = summarize(directory)
            if not report["integrity_ok"]:
                raise IntegrityError("저장한 실행 결과의 검수가 실패했습니다")
            atomic_json(directory / "status.json", {"at_utc": now(), "status": "complete" if report["complete"] else "bounded_stop",
                        "saved": report["saved"], "planned": report["planned"], "quality_flags": report["quality_flags"],
                        "no_automatic_research_success_claim": True})
        except BaseException as error:
            atomic_json(directory / "status.json", {"at_utc": now(), "status": "stopped_on_error",
                        "error_type": type(error).__name__, "error": str(error), "traceback": traceback.format_exc(),
                        "saved_records_preserved": True, "automatic_retry": False})
            raise
        finally:
            signal.signal(signal.SIGTERM, previous)
            for model in models.values():
                with contextlib.suppress(Exception):
                    model.close()
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--inputs", required=True)
    p.add_argument("--config", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--session")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--transition-ab", action="store_true", help="수신 즉답의 닫기 태그와 전환 문장 추가를 비교")
    mode.add_argument("--offline-b-only", action="store_true", help="오프라인 전환 문장 조건과 단독 전체 풀이를 비교")
    p.add_argument("--reuse-controls", help="같은 입력·모델·설정의 기준선 결과를 읽기 전용으로 재사용할 경로")
    p.add_argument("--reuse-tag-only", action="store_true", help="참조 실행의 일치하는 전환 문장 없는 A도 재사용")
    p.add_argument("--datasets", nargs="+", choices=list(COUNTS),
                   help="생략하면 기존 세 자료 전부; 선택하면 해당 자료 전체 문항만 새로 실행")
    for command in ("run", "supervise"):
        p = sub.add_parser(command)
        p.add_argument("directory")
        p.add_argument("--resume", action="store_true")
        if command == "run":
            p.add_argument("--max-cases", type=int)
    for command in ("audit", "summarize"):
        p = sub.add_parser(command)
        p.add_argument("directory")
    args = parser.parse_args()
    if args.command == "prepare":
        value = prepare(args.inputs, args.config, args.output, session=args.session, datasets=args.datasets,
                        transition_ab=args.transition_ab, reuse_controls=args.reuse_controls,
                        reuse_tag_only=args.reuse_tag_only, offline_b_only=args.offline_b_only)
        print(json.dumps({"fingerprint": value["fingerprint"], "planned": len(value["cases"])}))
    elif args.command == "run":
        run(args.directory, resume=args.resume, max_cases=args.max_cases)
    elif args.command == "supervise":
        supervise(args.directory, resume=args.resume)
    else:
        value = globals()[args.command](args.directory)
        print(json.dumps({k: v for k, v in value.items() if k != "groups"}, ensure_ascii=False))


if __name__ == "__main__":
    main()
