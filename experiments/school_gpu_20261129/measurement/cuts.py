import math
import re
from handoff.core import validate_text
from .prefix_budget import BOUNDED_BOUNDARIES, NoUsablePrefixError, validate_prefix_cut

def _sentence_budget_count(ids, tokenizer, requested, text):
    """Find an exact sentence ending without exceeding original-token budget."""
    count = requested
    prefix = tokenizer.decode(ids[:count], skip_special_tokens=False)
    while count and ("\ufffd" in prefix or not text.startswith(prefix)):
        count -= 1
        prefix = tokenizer.decode(ids[:count], skip_special_tokens=False)
    if not prefix.strip():
        raise NoUsablePrefixError("출력 예산 안에 비어 있지 않은 유효한 부분 trace가 없습니다")

    # Whitespace after punctuation often belongs to the NEXT word's BPE token.
    ends = [m.end() for m in re.finditer(r"\n\s*\n|[.!?](?=\s|$)", text)
            if m.end() <= len(prefix)]
    decoded = {count: prefix}

    def decode(n):
        if n not in decoded:
            decoded[n] = tokenizer.decode(ids[:n], skip_special_tokens=False)
        return decoded[n]

    # Map the latest fitting boundary, preserving the original generated IDs.
    for end in reversed(ends):
        lo, hi = 1, count
        while lo < hi:
            mid = (lo + hi) // 2
            if len(decode(mid)) < end:
                lo = mid + 1
            else:
                hi = mid
        if decode(lo) == text[:end] and decode(lo).strip():
            return lo, None
    return count, "token"


def cut_trace(ids, tokenizer, ratio, boundary="sentence_budget"):
    """Keep legacy cuts reproducible; sentence_budget enforces the token cap."""
    if (
        isinstance(ratio, bool) or not isinstance(ratio, (int, float))
        or not math.isfinite(ratio) or not 0 < ratio <= 1
    ):
        raise ValueError("절단할 trace와 0 < ratio <= 1이 필요합니다")
    if not ids:
        raise NoUsablePrefixError("절단할 trace가 비었습니다")
    requested = max(1, math.floor(len(ids) * ratio))
    if boundary in BOUNDED_BOUNDARIES:
        requested = math.floor(len(ids) * ratio)
        if requested < 1:
            raise NoUsablePrefixError("부분 trace의 출력 예산이 한 토큰보다 작습니다")
    count = requested
    text = tokenizer.decode(ids, skip_special_tokens=False)
    fallback = None
    if boundary == "sentence_budget" and ratio < 1:
        count, fallback = _sentence_budget_count(ids, tokenizer, requested, text)
    elif boundary == "sentence" and ratio < 1:
        char_ends = [m.end() for m in re.finditer(r"\n\s*\n|[.!?](?:\s+|$)", text)]
        # 디코드된 문자열의 경계를 원래 토큰열에 역매핑한다. 재인코딩 비율로 대체하지 않는다.
        candidates = []
        for end in char_ends:
            lo, hi = 1, len(ids)
            while lo < hi:
                mid = (lo + hi) // 2
                if len(tokenizer.decode(ids[:mid], skip_special_tokens=False)) < end:
                    lo = mid + 1
                else:
                    hi = mid
            if tokenizer.decode(ids[:lo], skip_special_tokens=False) == text[:end]:
                candidates.append(lo)
        if candidates:
            count = min(candidates, key=lambda n: (abs(n - requested), n))
    elif boundary not in ("sentence", "sentence_budget", "token"):
        raise ValueError("boundary는 sentence, sentence_budget 또는 token이어야 합니다")
    prefix = tokenizer.decode(ids[:count], skip_special_tokens=False)
    # UTF-8 문자 중간 절단을 명시적으로 보정한다.
    while count and "\ufffd" in prefix:
        count -= 1
        prefix = tokenizer.decode(ids[:count], skip_special_tokens=False)
    if not prefix.strip():
        raise NoUsablePrefixError("절단 결과가 비었습니다")
    try:
        validate_text(prefix)
    except ValueError as error:
        raise NoUsablePrefixError(str(error)) from error
    cut = {
        "text": prefix,
        "token_ids": ids[:count],
        "requested_ratio": ratio,
        "actual_ratio": count / len(ids),
        "tokens": count,
        "full_tokens": len(ids),
        "boundary": boundary,
    }
    if boundary == "sentence_budget":
        cut["boundary_fallback"] = fallback
    validate_prefix_cut(cut, ids, ratio, boundary, trace_text=text, tokenizer=tokenizer)
    return cut
