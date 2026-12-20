"""Read-only checks of saved handoffs and scoring; no model downloads or generation."""

from __future__ import annotations

import math
from pathlib import Path

from .backend import MockTokenizer
from .core import (
    CONTROL_MARKERS,
    NOTHINKING_PREFILL,
    ModelSpec,
    atomic_json,
    digest,
    evaluate_output,
    extract_answer,
    question_prompt,
    read_json,
    score,
)
from .contracts import answer_domain, constraint_metadata
from .data import load_items
from .exposure import exposure_audit
from .plan import FG_ANSWER_TOKENS, FREE_GENERATION_CONDITIONS, OFFLINE_TRANSFER
from .prefix_budget import BOUNDED_BOUNDARIES, LEGACY_MESSAGE, summarize_prefix_budgets
from .reuse import audit_solo_reuse


def trace_from_raw(raw, prompt, spec, *, allow_empty=False):
    """Return raw trace and answer suffix; None suffix means no valid closed trace."""
    if prompt.rstrip().endswith(spec.opening.rstrip()):
        body = raw
    else:
        position = raw.find(spec.opening)
        if position < 0 or raw[:position].strip():
            return None, None
        body = raw[position + len(spec.opening) :]
    end = body.find(spec.closing)
    trace = body[:end] if end >= 0 else body
    if (not trace.strip() and not allow_empty) or any(marker in trace for marker in CONTROL_MARKERS):
        return None, None
    return trace, body[end + len(spec.closing) :] if end >= 0 else None


def continuation_from_raw(raw, spec):
    """Free generation starts inside the open thinking block: no opening tag.

    Returns (continued thought, answer suffix); the suffix is None when thinking
    never closed or the thought holds control markers.
    """
    end = raw.find(spec.closing)
    trace = raw[:end] if end >= 0 else raw
    if end < 0 or any(marker in trace for marker in CONTROL_MARKERS):
        return trace, None
    return trace, raw[end + len(spec.closing):]


def audit_fg_budget(row, gen, manifest, spec, issue, path):
    """Free generation reserves closing and answer inside one bounded request."""
    budget = row.get("free_generation_budget") or {}
    bounded = gen.get("bounded_thinking") or {}
    continuation = row.get("continuation") or {}
    try:
        effective = budget["effective_thought_tokens"]
        expected = min(
            manifest["config"]["provider_max_new_tokens"],
            budget["context_limit"] - budget["input_tokens"] - FG_ANSWER_TOKENS
            - budget["closing_tokens"],
        )
        ok = (
            budget["requested_thought_tokens"] == manifest["config"]["provider_max_new_tokens"]
            and budget["answer_tokens"] == FG_ANSWER_TOKENS
            and effective == expected and effective >= 1
            and (manifest["synthetic"] or budget["input_tokens"] == gen["input_tokens"])
            and gen["output_tokens"] <= effective + budget["closing_tokens"] + FG_ANSWER_TOKENS
            and bounded.get("limit") == effective
            and continuation.get("tokens") == bounded.get("trace_tokens")
            and continuation.get("tokens", effective + 1) <= effective
            and continuation.get("termination") == bounded.get("termination")
            and continuation.get("natural_close") is (bounded.get("termination") == "natural")
        )
    except (KeyError, TypeError):
        ok = False
    if not ok:
        issue("fg_budget", "free generation의 풀이 상한·답 예약·종료 기록이 서로 맞지 않습니다", path)


def audit_run(directory, *, data_path=None, output=None, require_complete=True):
    directory = Path(directory)
    output = Path(output) if output is not None else directory / "audit.json"
    protected = {directory / name for name in (
        "manifest.json", "plan.json", "data_snapshot.json", "run_config.json"
    )}
    if data_path is not None:
        protected.update({Path(data_path), Path(str(data_path) + ".meta.json")})
    if output.resolve() in {p.resolve() for p in protected} or any(
        (directory / name).resolve() in output.resolve().parents
        for name in ("records", "logs", "environment", "inputs")
    ):
        raise ValueError(
            "검수 보고서로 문항·manifest·plan·records·logs·environment를 덮어쓸 수 없습니다"
        )
    errors, warnings = [], []
    counts = {
        name: 0
        for name in (
            "completed_records",
            "invalid_source_records",
            "records_with_answer",
            "records_without_answer",
            "correct_from_raw",
        )
    }

    def issue(code, message, file=None):
        errors.append({"code": code, "message": message, "file": str(file) if file else None})

    manifest, cases, items, records = {}, {}, {}, {}
    try:
        manifest = read_json(directory / "manifest.json")
        prompt_version = manifest["config"].get("prompt_version", 1)
        if prompt_version not in (1, 2, 3) or isinstance(prompt_version, bool):
            raise ValueError("알 수 없는 프롬프트 버전")
        if (manifest.get("record_schema_version", 1) >= 3) != (prompt_version >= 2):
            raise ValueError("기록 스키마와 프롬프트 버전이 일치하지 않습니다")
        plan = read_json(directory / "plan.json")
        if plan["fingerprint"] != manifest["fingerprint"]:
            issue("plan_fingerprint", "실행 계획의 fingerprint가 다릅니다")
        cases = plan["cases"]
        for case_id, case in cases.items():
            if digest(case["key"]) != case_id:
                issue("plan_key", "실행 계획의 key 해시가 다릅니다")
        if data_path is not None:
            data = load_items(data_path)
        else:
            snapshot = read_json(directory / "data_snapshot.json")
            data = snapshot["items"]
            if snapshot["data_digest"] != manifest["data_digest"]:
                issue("snapshot_digest", "문항 스냅샷의 선언된 해시가 다릅니다")
        if digest(data) != manifest["data_digest"]:
            issue("data_digest", "문항 원본과 manifest의 해시가 다릅니다")
        items = {item["id"]: item for item in data}
        if len(items) != len(data) or set(items) != set(manifest["item_ids"]):
            issue("item_ids", "문항 ID가 중복되었거나 manifest와 다릅니다")
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as error:
        issue("metadata", f"manifest/plan/문항 읽기 실패: {error}")

    for path in sorted((directory / "records").glob("*.json")):
        try:
            row = read_json(path)
            case_id = digest(row["key"])
            if case_id in records:
                issue("duplicate_record", "같은 조건의 기록이 중복되었습니다", path)
                continue
            records[case_id] = row
            if path.name != case_id + ".json":
                issue("record_filename", "기록 파일 이름과 key 해시가 다릅니다", path)
        except (OSError, ValueError, KeyError, TypeError) as error:
            issue("record_json", f"기록 읽기 실패: {error}", path)

    for case_id, row in records.items():
        path = directory / "records" / (case_id + ".json")
        try:
            case = cases.get(case_id)
            if case is None:
                issue("unexpected_record", "실행 계획에 없는 기록입니다", path)
                continue
            if row["fingerprint"] != manifest["fingerprint"]:
                issue("record_fingerprint", "다른 실행의 기록이 섞였습니다", path)
            # JSON booleans must remain booleans: False == 0 and True == 1.
            if (
                not isinstance(row.get("synthetic"), bool)
                or not isinstance(manifest["synthetic"], bool)
                or row["synthetic"] is not manifest["synthetic"]
            ):
                issue("synthetic_mismatch", "모의 실행 여부가 manifest와 다릅니다", path)
            fields = (
                "item_id",
                "seed",
                "dataset",
                "condition",
                "provider",
                "receiver",
                "ratio",
                "budget",
            )
            if any(row.get(k) != case.get(k) for k in fields):
                issue("case_metadata", "문항/조건이 실행 계획과 다릅니다", path)
            item = items[row["item_id"]]
            if prompt_version == 3 and not manifest["synthetic"]:
                timing_fields = []
                if row["condition"] in ("solo_on", "solo_off", "solo_nothinking"):
                    timing_fields = ["solo_request_seconds", "solo_prompt_seconds", "trace_parse_seconds"]
                elif row["condition"] in OFFLINE_TRANSFER:
                    timing_fields = ["handoff_processing_seconds"]
                    if row["status"] == "completed":
                        timing_fields.append("receiver_request_seconds")
                    elif row.get("reason") == "receiver_context_limit":
                        timing_fields.append("failed_receiver_request_seconds")
                for field in timing_fields:
                    value = row.get(field)
                    if (isinstance(value, bool) or not isinstance(value, (int, float))
                            or not math.isfinite(value) or value < 0):
                        issue("request_timing", "실제 요청 시간 기록이 없거나 유효하지 않습니다: " + field, path)
                if row["condition"] == "solo_on":
                    for ratio, cut in row.get("cuts", {}).items():
                        if "error" not in cut:
                            value = (row.get("cut_processing_seconds") or {}).get(ratio)
                            if (isinstance(value, bool) or not isinstance(value, (int, float))
                                    or not math.isfinite(value) or value < 0):
                                issue("request_timing", "전달문을 자르는 처리 시간이 없습니다", path)
            if item["dataset"] != row["dataset"]:
                issue("dataset", "원본 문항과 기록의 dataset이 다릅니다", path)
            spec = ModelSpec(**manifest["models"][row["receiver"]])
            free = row["condition"] in FREE_GENERATION_CONDITIONS
            on = row["condition"] in ("solo_on", "online_solo_on") or free
            if row["status"] == "invalid_source":
                counts["invalid_source_records"] += 1
                expected = None if item["kind"] == "olympiad" else False
                if row["evaluation"]["correct"] is not expected or row.get("generation"):
                    issue(
                        "invalid_source_score",
                        "무효 제공 trace가 생성 성공/정답으로 기록됐습니다",
                        path,
                    )
            elif row["status"] == "completed":
                counts["completed_records"] += 1
                gen = row["generation"]
                raw, prompt = gen["raw_text"], row["prompt"]
                if not isinstance(raw, str) or not isinstance(prompt, str):
                    raise ValueError("생성 원문과 프롬프트는 문자열이어야 합니다")
                if row["receiver_thinking"] is not on:
                    issue("thinking_mode", "기록의 thinking 설정이 조건과 다릅니다", path)
                if question_prompt(item, prompt_version) not in prompt:
                    issue("question_prompt", "원본 질문이 프롬프트와 다릅니다", path)
                if row["condition"] in ("solo_nothinking", "online_solo_nothinking"):
                    expected_box = (f"<think>\n{NOTHINKING_PREFILL}\n</think>\n\n"
                                    if spec.family.startswith("qwen") else
                                    spec.opening + NOTHINKING_PREFILL + spec.closing)
                    if (not manifest["config"].get("nothinking_baseline") or not prompt.endswith(expected_box)
                            or row.get("prefix") or row.get("donor_generation")):
                        issue("nothinking_prefill", "단독 NoThinking 더미 문장 또는 제공 모델 기록이 잘못됐습니다", path)
                if (manifest["config"].get("nothinking_baseline") and spec.family.startswith("qwen")
                        and row["condition"] in ("solo_off", "online_solo_off")
                        and not prompt.endswith("<think>\n\n</think>\n\n")):
                    issue("solo_off_prefill", "Qwen 단독 OFF의 빈 thinking 블록이 다릅니다", path)
                if len(gen["ids"]) != gen["output_tokens"]:
                    issue("output_tokens", "실제 토큰 ID 개수와 출력 길이가 다릅니다", path)
                if free:
                    audit_fg_budget(row, gen, manifest, spec, issue, path)
                elif manifest["config"].get("fit_context") and not manifest["synthetic"]:
                    budget = gen.get("token_budget", {})
                    requested = manifest["config"][
                        "provider_max_new_tokens" if on else "receiver_max_new_tokens"
                    ]
                    limit = budget.get("context_limit")
                    effective = budget.get("effective_new_tokens")
                    if (
                        type(limit) is not int or type(effective) is not int
                        or budget.get("requested_new_tokens") != requested
                        or effective != min(requested, limit - gen["input_tokens"])
                        or not 0 < gen["output_tokens"] <= effective
                    ):
                        issue("token_budget", "기록된 요청 상한과 실제 컨텍스트 예산이 다릅니다", path)
                chunk = manifest["config"].get("prefill_chunk_size")
                if chunk and not manifest["synthetic"]:
                    expected_chunk = chunk if gen["input_tokens"] > chunk else None
                    if gen.get("prefill_chunk_size") != expected_chunk:
                        issue("prefill_chunk", "기록된 입력 처리 구간 크기가 설정과 다릅니다", path)
                if any(isinstance(token, bool) or not isinstance(token, int) or token < 0 for token in gen["ids"]):
                    issue("token_ids", "유효하지 않은 생성 토큰 ID입니다", path)
                if manifest["synthetic"] and MockTokenizer().decode(gen["ids"]) != raw:
                    issue("mock_decode", "모의 생성 토큰과 원문이 다릅니다", path)
                if free:
                    trace, suffix = continuation_from_raw(raw, spec)
                    saved = row.get("continuation") or {}
                    status = "complete" if suffix is not None else (
                        "unclosed" if spec.closing not in raw else "invalid_trace")
                    if saved.get("text") != trace or saved.get("status") != status:
                        issue("continuation", "저장된 이어 쓴 thinking이 생성 원문과 다릅니다", path)
                else:
                    trace, suffix = trace_from_raw(
                        raw, prompt, spec,
                        allow_empty=manifest["config"].get("source_failure_policy") == "record",
                    ) if on else (None, raw)
                actual_answer = extract_answer(suffix) if suffix is not None else None
                expected = score(actual_answer, item["answer"], item["kind"])
                if prompt_version >= 2:
                    reconstructed = evaluate_output(
                        {**gen, "text": suffix or "", "answer_raw_text": suffix or ""},
                        item, not on, strict=True,
                    )
                    expected = reconstructed["correct"]
                    for field in (
                        "answer_value_valid", "output_contract_valid", "strict_answer_only",
                        "reasoning_marker_generated", "extra_text_outside_answer", "answer_completed",
                    ):
                        if row["evaluation"].get(field) is not reconstructed[field]:
                            issue("output_contract", f"실제 원문과 {field}가 다릅니다", path)
                    if manifest["config"].get("answer_policy") == "finite":
                        if gen.get("answer_constraint") != constraint_metadata(answer_domain(item), on):
                            issue("answer_constraint", "답변 제약이 문항 입력/실행 정책과 다릅니다", path)
                if free and not (row.get("continuation") or {}).get("natural_close"):
                    # A thought stopped by the cap is a retained failure; its forced
                    # answer stays only in answer_evaluation.
                    if expected is not None:
                        expected = False
                    if row["evaluation"].get("full_reasoning_incomplete") is not True:
                        issue("full_reasoning", "상한에서 멈춘 이어 쓴 풀이가 실패로 표시되지 않았습니다", path)
                counts[
                    "records_with_answer" if actual_answer is not None else "records_without_answer"
                ] += 1
                counts["correct_from_raw"] += expected is True
                if row["evaluation"].get("answer") != actual_answer:
                    issue(
                        "answer_mismatch",
                        "기록된 답이 실제 생성 원문에서 추출한 답과 다릅니다",
                        path,
                    )
                if row["evaluation"]["correct"] is not expected:
                    issue(
                        "score_mismatch",
                        "실제 생성 답과 원본 정답으로 다시 채점한 결과가 다릅니다",
                        path,
                    )
                if row["evaluation"].get("answer_format_valid") is not (actual_answer is not None):
                    issue("answer_format", "실제 답 태그와 형식 성공 플래그가 다릅니다", path)
                if on and row.get("trace") and row["trace"].get("status") == "complete":
                    if row["trace"]["text"] != trace or suffix is None:
                        issue("trace_text", "저장된 제공 trace가 생성 원문과 다릅니다", path)
                    for ratio, cut in row.get("cuts", {}).items():
                        if "error" in cut:
                            continue
                        tokens, ids = cut["tokens"], row["trace"]["ids"]
                        if (
                            isinstance(tokens, bool) or not isinstance(tokens, int)
                            or not 0 < tokens <= len(ids)
                            or cut["token_ids"] != ids[:tokens]
                            or cut["full_tokens"] != len(ids)
                            or cut["actual_ratio"] != tokens / len(ids)
                            or cut["requested_ratio"] != float(ratio)
                            or not cut["text"].strip()
                            or not row["trace"]["text"].startswith(cut["text"])
                            or any(marker in cut["text"] for marker in CONTROL_MARKERS)
                        ):
                            issue("source_cut", "제공 cut이 trace의 토큰/문자열 앞부분과 다릅니다", path)
                        if manifest["config"]["boundary"] in BOUNDED_BOUNDARIES and (
                            cut.get("boundary") != manifest["config"]["boundary"]
                            or tokens > math.floor(len(ids) * float(ratio))
                            or len(cut["token_ids"]) > math.floor(len(ids) * float(ratio))
                        ):
                            issue("source_cut_budget", "부분 trace가 선언된 토큰 예산을 넘었습니다", path)
                    if prompt_version >= 2:
                        for cut in row.get("cuts", {}).values():
                            if "error" not in cut and cut.get("exposure") != exposure_audit(
                                cut["text"], item["answer"], item["kind"], version=manifest.get("exposure_detector_version", 2)
                            ):
                                issue("exposure", "제공 cut의 노출 탐지 근거가 원문과 다릅니다", path)
            else:
                issue("record_status", "알 수 없는 기록 상태입니다", path)

            if ("gold" in row and row["gold"] != item["answer"]) or (
                "kind" in row and row["kind"] != item["kind"]
            ):
                issue("judgment_fields", "기록의 정답/문항 유형이 문항 스냅샷과 다릅니다", path)
            if row["condition"] in OFFLINE_TRANSFER:
                source_key = ["solo_on", row["item_id"], row["provider"], row["seed"]]
                source = records.get(digest(source_key))
                if source is None:
                    issue("source_missing", "전달에 사용한 제공 기록이 없습니다", path)
                    continue
                if manifest.get("record_schema_version", 1) >= 2 or "source_record_digest" in row:
                    if row.get("source_record_key") != source_key or row.get(
                        "source_record_digest"
                    ) != digest(source):
                        issue("source_digest", "제공 기록 참조 또는 스냅샷 해시가 다릅니다", path)
                else:
                    warnings.append(
                        {
                            "code": "legacy_source",
                            "file": str(path),
                            "message": "구버전 기록에는 제공 스냅샷 해시가 없습니다",
                        }
                    )
                if row["status"] == "completed":
                    prefix = row["prefix"]
                    if prefix != source["cuts"].get(str(row["ratio"])):
                        issue(
                            "source_cut",
                            "전달 prefix가 제공 trace의 저장된 절단 결과와 다릅니다",
                            path,
                        )
                    if source["trace"]["status"] != "complete" or (
                        prefix["token_ids"] != source["trace"]["ids"][: prefix["tokens"]]
                    ):
                        issue(
                            "source_tokens",
                            "prefix 토큰이 완결된 제공 trace의 앞부분과 다릅니다",
                            path,
                        )

            if row["status"] == "completed" and row["condition"] in (
                *OFFLINE_TRANSFER,
                "online_handoff",
                "online_handoff_fg",
            ):
                prefix = row["prefix"]
                if not prefix["text"].strip() or any(m in prefix["text"] for m in CONTROL_MARKERS):
                    issue("prefix_text", "전달 prefix가 비어 있거나 제어 토큰이 있습니다", path)
                if row["condition"] in ("online_handoff", "online_handoff_fg"):
                    donor_spec = ModelSpec(**manifest["models"][row["provider"]])
                    donor = row["donor_generation"]
                    if len(donor["ids"]) != donor["output_tokens"]:
                        issue("donor_tokens", "제공 생성의 토큰 개수와 출력 길이가 다릅니다", path)
                    if question_prompt(item, prompt_version) not in row["donor_prompt"]:
                        issue(
                            "donor_question", "제공 모델에 전달한 질문이 원본 문항과 다릅니다", path
                        )
                    donor_trace, _ = trace_from_raw(
                        row["donor_generation"]["raw_text"], row["donor_prompt"], donor_spec
                    )
                    if donor_trace is None or not donor_trace.startswith(prefix["text"]):
                        issue(
                            "online_source",
                            "온라인 prefix가 해당 제공 생성 원문의 앞부분과 다릅니다",
                            path,
                        )
                if free:
                    suffix = spec.opening + "\n" + prefix["text"]
                elif spec.family.startswith("qwen"):
                    suffix = spec.opening + "\n" + prefix["text"] + "\n" + spec.closing + "\n\n"
                else:
                    suffix = spec.opening + prefix["text"] + spec.closing
                if not row["prompt"].endswith(suffix):
                    issue(
                        "prefix_prompt",
                        "수신 프롬프트에 동일 prefix가 닫힌 trace로 주입되지 않았습니다",
                        path,
                    )
                if prompt_version >= 2:
                    expected_exposure = exposure_audit(prefix["text"], item["answer"], item["kind"],
                                                       version=manifest.get("exposure_detector_version", 2))
                    if row.get("exposure") != expected_exposure or row.get(
                        "gold_surface_match"
                    ) is not expected_exposure["gold_surface_match"]:
                        issue("exposure", "전달 노출 플래그/근거가 원문과 다릅니다", path)
        except (OSError, ValueError, KeyError, TypeError, AttributeError, OverflowError) as error:
            issue("record_validation", f"기록 검수 실패: {error}", path)

    errors.extend(audit_solo_reuse(directory, manifest, records))
    missing = sorted(set(cases) - set(records))
    config = manifest.get("config")
    boundary = config.get("boundary") if isinstance(config, dict) else None
    prefix_budget = summarize_prefix_budgets(records.values(), boundary)
    if boundary == "sentence":
        warnings.append({"code": "legacy_unbounded_boundary", "message": LEGACY_MESSAGE})
    if prefix_budget["compliant"] is False:
        warnings.append({
            "code": "prefix_budget_exceeded",
            "message": "실제 전달량이 요청 상한을 넘었습니다. 정확한 비율별 효과로 해석하지 마세요.",
        })
    result = {
        "audit_schema_version": 1,
        "fingerprint": manifest.get("fingerprint"),
        "synthetic": manifest.get("synthetic"),
        "integrity_ok": not errors,
        "complete": bool(cases) and not missing,
        "ok": not errors and prefix_budget["compliant"] is not False
        and (not require_complete or (bool(cases) and not missing)),
        "prefix_budget_ok": prefix_budget["compliant"],
        "prefix_budget": prefix_budget,
        "expected_records": len(cases),
        "actual_records": len(records),
        "counts": counts,
        "missing_case_ids": missing,
        "errors": errors,
        "warnings": warnings,
        "scope": "saved_record_consistency_and_raw_answer_regrading_no_model_execution",
        "limitations": "추론의 논리적 타당성 및 실제 모델 토큰 ID의 재디코딩은 검증하지 않습니다.",
    }
    atomic_json(output, result)
    return result
