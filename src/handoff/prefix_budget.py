"""Offline prefix-budget contracts. No tokenizers, model imports, or GPU work."""

import math


BOUNDED_BOUNDARIES = ("token", "sentence_budget")
LEGACY_MESSAGE = (
    "sentence는 요청 토큰 상한을 보장하지 않습니다. 새 부분 풀이 실험에는 "
    "token 또는 sentence_budget을 사용하세요. 구버전 재현에만 "
    "--allow-legacy-boundary를 명시하세요."
)


class NoUsablePrefixError(ValueError):
    """The trace itself has no nonempty, usable prefix within the requested budget."""


class PrefixIntegrityError(ValueError):
    """A cut violates provenance or its cap; this is not a short-trace case."""


def prefix_budget_policy(config, *, online=False, allow_legacy_boundary=False):
    partial = sorted({r for r in config["ratios"] + config["self_ratios"] if r < 1})
    legacy = not online and bool(partial) and config["boundary"] == "sentence"
    return {
        "scope": "offline_ratio_prefixes_only",
        "applies": not online,
        "boundary": config["boundary"],
        "partial_ratios": partial,
        "cap_guaranteed_by_policy": config["boundary"] in BOUNDED_BOUNDARIES
        if not online else None,
        "legacy_opt_in": bool(legacy and allow_legacy_boundary),
        "ready": not legacy or allow_legacy_boundary,
        "message": LEGACY_MESSAGE if legacy else None,
    }


def validate_prefix_cut(cut, trace_ids, ratio, boundary, *, trace_text=None, tokenizer=None):
    """Check original-token length and provenance before a receiver request."""
    full = len(trace_ids)
    ids = cut.get("token_ids")
    count = len(ids) if isinstance(ids, list) else 0
    if (
        full == 0 or count == 0 or count > full
        or type(cut.get("tokens")) is not int or cut["tokens"] != count
        or type(cut.get("full_tokens")) is not int or cut["full_tokens"] != full
        or ids != trace_ids[:count]
        or cut.get("requested_ratio") != ratio
        or cut.get("actual_ratio") != count / full
        or cut.get("boundary") != boundary
        or not isinstance(cut.get("text"), str) or not cut["text"].strip()
        or (trace_text is not None and not trace_text.startswith(cut["text"]))
    ):
        raise PrefixIntegrityError("부분 풀이의 토큰 수·원본 앞부분·절단 설정이 일치하지 않습니다")
    if boundary in BOUNDED_BOUNDARIES and count > math.floor(full * ratio):
        raise PrefixIntegrityError("부분 풀이가 요청 토큰 상한을 넘었습니다")
    if tokenizer is not None and tokenizer.decode(ids, skip_special_tokens=False) != cut["text"]:
        raise PrefixIntegrityError("전달 문자열이 제공 모델의 원본 부분 토큰을 해독한 결과와 다릅니다")


def summarize_prefix_budgets(records, boundary):
    """Count cached source cuts and actually consumed prefixes separately."""
    records = list(records)
    source = {"checked": 0, "partial": 0, "over_budget": 0, "partial_over_budget": 0}
    receivers = {
        name: {"checked": 0, "partial": 0, "over_budget": 0, "partial_over_budget": 0}
        for name in ("handoff", "self")
    }
    def source_key(row, model_field):
        # Bad JSON field types must be reported by audit, not crash this summary.
        return tuple(str(row.get(k)) for k in ("item_id", model_field, "seed"))

    by_source = {
        source_key(r, "receiver"): r
        for r in records if r.get("condition") == "solo_on"
    }
    examples, unverifiable = [], 0

    def add(stats, row, cut, full, ratio, location):
        nonlocal unverifiable
        try:
            if (
                type(full) is not int or full < 1
                or isinstance(ratio, bool) or not isinstance(ratio, (int, float))
                or not math.isfinite(ratio) or not 0 < ratio <= 1
                or not isinstance(cut.get("token_ids"), list) or not cut["token_ids"]
            ):
                raise ValueError("unverifiable prefix")
            count = len(cut["token_ids"])
            limit = math.floor(full * ratio)
            stats["checked"] += 1
            stats["partial"] += ratio < 1
            if count > limit:
                stats["over_budget"] += 1
                stats["partial_over_budget"] += ratio < 1
                if len(examples) < 8:
                    examples.append({
                        "location": location, "key": row.get("key"), "ratio": ratio,
                        "actual_tokens": count, "requested_token_cap": limit,
                        "full_tokens": full,
                    })
        except (AttributeError, TypeError, ValueError, OverflowError):
            unverifiable += 1

    for row in records:
        if row.get("condition") == "solo_on":
            trace = row.get("trace")
            if not isinstance(trace, dict):
                unverifiable += 1
                continue
            ids = trace.get("ids")
            if trace.get("status") != "complete" or not isinstance(ids, list):
                continue
            cuts = row.get("cuts", {})
            if not isinstance(cuts, dict):
                unverifiable += 1
                continue
            for ratio, cut in cuts.items():
                if not isinstance(cut, dict):
                    unverifiable += 1
                    continue
                if isinstance(cut, dict) and "error" not in cut:
                    try:
                        ratio = float(ratio)
                    except (TypeError, ValueError):
                        unverifiable += 1
                        continue
                    add(source, row, cut, len(ids), ratio, "source_cut")
        elif row.get("condition") in ("handoff", "self") and row.get("status") == "completed":
            donor = by_source.get(source_key(row, "provider"), {})
            trace = donor.get("trace")
            ids = trace.get("ids") if isinstance(trace, dict) else None
            if not isinstance(ids, list) or not isinstance(row.get("prefix"), dict):
                unverifiable += 1
                continue
            add(receivers[row["condition"]], row, row["prefix"], len(ids), row.get("ratio"),
                row["condition"])
    checked = source["checked"] + sum(s["checked"] for s in receivers.values())
    exceeded = source["over_budget"] + sum(s["over_budget"] for s in receivers.values())
    return {
        "boundary": boundary, "bounded_policy": boundary in BOUNDED_BOUNDARIES,
        "source_cuts": source, "receiver_prefixes": receivers,
        "unverifiable": unverifiable,
        "compliant": False if exceeded else None if not checked or unverifiable else True,
        "examples": examples,
        "scope": "original_source_token_count_not_receiver_retokenization_or_semantic_review",
    }
