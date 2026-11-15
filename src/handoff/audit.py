"""Read-only checks of saved handoffs and scoring; no model downloads or generation."""

from __future__ import annotations

from pathlib import Path

from .backend import MockTokenizer
from .core import (
    CONTROL_MARKERS,
    ModelSpec,
    atomic_json,
    digest,
    extract_answer,
    question_prompt,
    read_json,
    score,
)
from .data import load_items


def trace_from_raw(raw, prompt, spec):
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
    if not trace.strip() or any(marker in trace for marker in CONTROL_MARKERS):
        return None, None
    return trace, body[end + len(spec.closing) :] if end >= 0 else None


def audit_run(directory, *, data_path=None, output=None, require_complete=True):
    directory = Path(directory)
    output = Path(output) if output is not None else directory / "audit.json"
    protected = {directory / name for name in ("manifest.json", "plan.json", "data_snapshot.json")}
    if data_path is not None:
        protected.update({Path(data_path), Path(str(data_path) + ".meta.json")})
    if output.resolve() in {p.resolve() for p in protected} or any(
        (directory / name).resolve() in output.resolve().parents
        for name in ("records", "logs", "environment")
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
            if row.get("synthetic") is not manifest["synthetic"]:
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
            if item["dataset"] != row["dataset"]:
                issue("dataset", "원본 문항과 기록의 dataset이 다릅니다", path)
            spec = ModelSpec(**manifest["models"][row["receiver"]])
            on = row["condition"] in ("solo_on", "online_solo_on")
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
                if question_prompt(item) not in prompt:
                    issue("question_prompt", "원본 질문이 프롬프트와 다릅니다", path)
                if len(gen["ids"]) != gen["output_tokens"]:
                    issue("output_tokens", "실제 토큰 ID 개수와 출력 길이가 다릅니다", path)
                if any(isinstance(token, bool) or not isinstance(token, int) or token < 0 for token in gen["ids"]):
                    issue("token_ids", "유효하지 않은 생성 토큰 ID입니다", path)
                if manifest["synthetic"] and MockTokenizer().decode(gen["ids"]) != raw:
                    issue("mock_decode", "모의 생성 토큰과 원문이 다릅니다", path)
                trace, suffix = trace_from_raw(raw, prompt, spec) if on else (None, raw)
                actual_answer = extract_answer(suffix) if suffix is not None else None
                expected = score(actual_answer, item["answer"], item["kind"])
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
            else:
                issue("record_status", "알 수 없는 기록 상태입니다", path)

            if row["condition"] in ("handoff", "self"):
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
                "handoff",
                "self",
                "online_handoff",
            ):
                prefix = row["prefix"]
                if not prefix["text"].strip() or any(m in prefix["text"] for m in CONTROL_MARKERS):
                    issue("prefix_text", "전달 prefix가 비어 있거나 제어 토큰이 있습니다", path)
                if row["condition"] == "online_handoff":
                    donor_spec = ModelSpec(**manifest["models"][row["provider"]])
                    donor = row["donor_generation"]
                    if len(donor["ids"]) != donor["output_tokens"]:
                        issue("donor_tokens", "제공 생성의 토큰 개수와 출력 길이가 다릅니다", path)
                    if question_prompt(item) not in row["donor_prompt"]:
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
                if spec.family.startswith("qwen"):
                    suffix = spec.opening + "\n" + prefix["text"] + "\n" + spec.closing + "\n\n"
                else:
                    suffix = spec.opening + prefix["text"] + spec.closing
                if not row["prompt"].endswith(suffix):
                    issue(
                        "prefix_prompt",
                        "수신 프롬프트에 동일 prefix가 닫힌 trace로 주입되지 않았습니다",
                        path,
                    )
        except (OSError, ValueError, KeyError, TypeError, AttributeError, OverflowError) as error:
            issue("record_validation", f"기록 검수 실패: {error}", path)

    missing = sorted(set(cases) - set(records))
    result = {
        "audit_schema_version": 1,
        "fingerprint": manifest.get("fingerprint"),
        "synthetic": manifest.get("synthetic"),
        "integrity_ok": not errors,
        "complete": bool(cases) and not missing,
        "ok": not errors and (not require_complete or (bool(cases) and not missing)),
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
