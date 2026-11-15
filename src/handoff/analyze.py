from __future__ import annotations

import csv
import re
from collections import Counter
from pathlib import Path

from .core import CONTROL_MARKERS, atomic_json, read_json


def _ngram_repetition_ratio(text: str, n: int = 5, threshold: int = 2) -> float:
    """n-gram 중 threshold 초과 반복 비율 (반복 위치 수 / 전체 위치 수)."""
    words = text.split()
    if len(words) < n:
        return 0.0
    ngrams = [tuple(words[i : i + n]) for i in range(len(words) - n + 1)]
    counts = Counter(ngrams)
    repeated = sum(count for count in counts.values() if count > threshold)
    return repeated / len(ngrams)


def _max_repeated_span(
    text: str, span_lengths: tuple = (50, 100, 200, 500), stride: int = 25
) -> int:
    """반복 발견된 가장 긴 span 길이(chars) 반환. 없으면 0."""
    for span_len in sorted(span_lengths, reverse=True):
        if len(text) < span_len:
            continue
        seen: set[str] = set()
        for i in range(0, len(text) - span_len + 1, stride):
            span = text[i : i + span_len]
            if span in seen:
                return span_len
            seen.add(span)
    return 0


def _classify_record(record: dict) -> dict:
    """
    finish_reason=="length" 단일 기록을 분류한다.
    우선순위: D → B → C → A  (E는 예외 — 현재 로직에서 도달 불가)
    """
    gen = record.get("generation") or {}
    raw_text = gen.get("raw_text") or ""
    trace = record.get("trace") or {}
    evaluation = record.get("evaluation") or {}

    output_tokens = gen.get("output_tokens")
    finish_reason = gen.get("finish_reason")
    trace_status = trace.get("status") if trace else None
    answer_format_valid = evaluation.get("answer_format_valid", False)

    ngram_ratio = _ngram_repetition_ratio(raw_text)
    max_span = _max_repeated_span(raw_text)
    answer_tags = len(re.findall(r"<answer>(.*?)</answer>", raw_text, flags=re.S))
    has_control_markers = any(m in raw_text for m in CONTROL_MARKERS)

    # D: invalid_trace 또는 control marker 포함
    is_D = trace_status == "invalid_trace" or has_control_markers
    # B: 5-gram 반복 비율 > 0.40
    is_B = ngram_ratio > 0.40
    # C: answer 태그 발견 AND answer_format_valid=False
    is_C = answer_tags > 0 and not answer_format_valid

    if is_D:
        tag, label = "D", "TEMPLATE_OR_GENERATION_ERROR"
    elif is_B:
        tag, label = "B", "REPETITION_LOOP"
    elif is_C:
        tag, label = "C", "ANSWER_REACHED_BUT_NOT_FINALIZED"
    else:
        tag, label = "A", "NORMAL_TRUNCATION"

    return {
        "tag": tag,
        "label": label,
        "ngram_repetition_ratio": ngram_ratio,
        "max_repeated_span_chars": max_span,
        "output_tokens": output_tokens,
        "finish_reason": finish_reason,
        "trace_status": trace_status,
        "answer_tags_found": answer_tags,
        "answer_format_valid": answer_format_valid,
    }


def analyze_truncation(
    directory: str,
    output_dir: str | None = None,
    condition_filter: str | None = None,
    receiver_filter: str | None = None,
) -> dict:
    """finish_reason=="length" 기록을 자동 분류하고 analysis.json + analysis.csv 저장."""
    directory = Path(directory)
    if output_dir is None:
        output_dir = directory / "analysis"
    output_dir = Path(output_dir)

    all_records = [read_json(p) for p in sorted((directory / "records").glob("*.json"))]

    truncated = []
    for r in all_records:
        gen = r.get("generation") or {}
        if gen.get("finish_reason") != "length":
            continue
        if condition_filter is not None and r.get("condition") != condition_filter:
            continue
        if receiver_filter is not None and r.get("receiver") != receiver_filter:
            continue
        truncated.append(r)

    results = []
    for r in truncated:
        classified = _classify_record(r)
        results.append(
            {
                "item_id": r["item_id"],
                "condition": r["condition"],
                "receiver": r.get("receiver"),
                "seed": r.get("seed"),
                **classified,
            }
        )

    tag_summary = {t: sum(1 for x in results if x["tag"] == t) for t in "ABCDE"}
    output = {
        "directory": str(directory),
        "total_records": len(all_records),
        "length_limited": len(truncated),
        "condition_filter": condition_filter,
        "receiver_filter": receiver_filter,
        "tag_summary": tag_summary,
        "results": results,
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    atomic_json(output_dir / "analysis.json", output)

    if results:
        fields = list(results[0].keys())
        with (output_dir / "analysis.csv").open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            writer.writerows(results)

    return output
