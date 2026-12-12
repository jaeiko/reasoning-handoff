from __future__ import annotations

import hashlib
import json
import math
import os
import re
import tempfile
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from pathlib import Path

from .prefix_budget import BOUNDED_BOUNDARIES, validate_prefix_cut


# Nominal 8B models can contain more than 8,000,000,000 stored parameters.
# Use the same absolute safety limit before and after loading weights.
MAX_MODEL_PARAMETERS = 9_000_000_000


def digest(value) -> str:
    return hashlib.sha256(
        json.dumps(value, ensure_ascii=False, sort_keys=True).encode()
    ).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # Audits may be requested while a run finishes. Each writer needs its own
    # temporary file, so concurrent atomic replacements cannot consume it.
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=path.parent,
            prefix="." + path.name + ".", suffix=".tmp", delete=False,
        ) as handle:
            temporary = Path(handle.name)
            json.dump(value, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


@dataclass(frozen=True)
class ModelSpec:
    key: str
    repo: str
    revision: str
    family: str
    architecture: str
    parameters: int

    @property
    def opening(self):
        return "<|channel>thought\n" if self.family == "gemma4" else "<think>"

    @property
    def closing(self):
        return "<channel|>" if self.family == "gemma4" else "</think>"


MODELS = {
    m.key: m
    for m in [
        ModelSpec(
            "qwen35_4b",
            "Qwen/Qwen3.5-4B",
            "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a",
            "qwen35",
            "Qwen3_5ForConditionalGeneration",
            4659865088,
        ),
        ModelSpec(
            "gemma4_e2b",
            "google/gemma-4-E2B-it",
            "3e22461f65e89153144f8adb70e3b8c2cc9845a7",
            "gemma4",
            "Gemma4ForConditionalGeneration",
            5123178051,
        ),
        ModelSpec(
            "gemma4_e4b",
            "google/gemma-4-E4B-it",
            "ee0ef6023621cff504d758262d4e04895a5af4a2",
            "gemma4",
            "Gemma4ForConditionalGeneration",
            7996156490,
        ),
        ModelSpec(
            "qwen3_1_7b",
            "Qwen/Qwen3-1.7B",
            "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e",
            "qwen3",
            "Qwen3ForCausalLM",
            2031739904,
        ),
        ModelSpec(
            "qwen3_4b",
            "Qwen/Qwen3-4B",
            "1cfa9a7208912126459214e8b04321603b3df60c",
            "qwen3",
            "Qwen3ForCausalLM",
            4022468096,
        ),
        ModelSpec(
            "qwen3_8b",
            "Qwen/Qwen3-8B",
            "b968826d9c46dd6066d109eabc6255188de91218",
            "qwen3",
            "Qwen3ForCausalLM",
            8190735360,
        ),
    ]
}

NOTHINKING_PREFILL = "Okay, I think I have finished thinking."

CONTROL_MARKERS = (
    "<think>",
    "</think>",
    "<|channel>",
    "<channel|>",
    "<|think|>",
    "<|im_start|>",
    "<|im_end|>",
    "<|turn>",
    "<turn|>",
    "<eos>",
    "<bos>",
)


def validate_text(text):
    if not isinstance(text, str) or not text.strip():
        raise ValueError("비어 있는 입력 텍스트")
    for offset, char in enumerate(text):
        if (ord(char) < 32 and char not in "\n\r\t") or ord(char) == 127:
            raise ValueError(
                f"입력 텍스트 {offset}번째에 제어 문자 U+{ord(char):04X}가 있습니다. "
                "원문을 확인하고 별도 입력 버전으로 수정하세요"
            )
    if any(marker in text for marker in CONTROL_MARKERS):
        raise ValueError("문제 또는 trace에 채팅 제어 토큰이 들어 있습니다")


def question_prompt(item, version=1):
    # 정답·해설·오류 분석용 메타데이터는 프롬프트에 넣지 않는다.
    validate_text(item["question"])
    if version == 1:
        return item["question"] + "\n\nReturn your final answer as <answer>...</answer>."
    if version not in (2, 3):
        raise ValueError("지원하지 않는 질문 프롬프트 버전")
    if item["kind"] == "choice":
        from .contracts import choice_labels

        target = "one option label from " + ", ".join(choice_labels(item))
        detail = " Use the option label, not the option text or its numeric value."
    elif item["kind"] == "integer":
        target, detail = "a single integer", " Do not include units or a derivation."
    else:
        target, detail = "only the final answer", ""
    suffix = (
        "\n\nReturn " + target + "." + detail
        + " After any internal thinking, your final response must be exactly "
        "<answer>VALUE</answer>, replacing VALUE with your answer. "
        "Do not output explanations, reasoning steps, Markdown, or any other text "
        "outside this final answer."
    )
    if version == 3:
        # Exactly the tested remove_reasoning_ban intervention; never edit task text.
        suffix = suffix.replace(
            "Do not output explanations, reasoning steps, Markdown, or any other text "
            "outside this final answer.",
            "Do not output Markdown or any other text outside the final answer.",
        ).replace("Do not include units or a derivation.", "Do not include units.")
    return item["question"] + suffix


def make_prompt(tokenizer, spec, question, thinking, prefix=None):
    validate_text(question)
    if thinking and prefix is not None:
        raise ValueError(
            "수신 ON과 풀이 이식을 함께 사용하는 경로는 아직 지원하지 않습니다. "
            "전달문을 무시한 실험을 막기 위해 실행을 중단합니다"
        )
    if prefix:
        validate_text(prefix)
    base = tokenizer.apply_chat_template(
        [{"role": "user", "content": question}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=thinking,
    )
    if thinking:
        return base
    if spec.family.startswith("qwen"):
        suffix = "<think>\n\n</think>\n\n"
        if not base.endswith(suffix):
            raise ValueError("Qwen thinking OFF 템플릿이 예상과 다릅니다. 실행을 중단합니다")
        if prefix is not None:
            base = base[: -len(suffix)] + "<think>\n" + prefix + "\n</think>\n\n"
    else:
        if "<|think|>" in base or not base.endswith("<|turn>model\n"):
            raise ValueError("Gemma thinking OFF 템플릿이 예상과 다릅니다")
        if prefix is not None:
            base += spec.opening + prefix + spec.closing
    return base


def make_free_generation_prompt(tokenizer, spec, question, prefix):
    """Thinking-ON prompt whose open thinking block already holds the prefix.

    The receiver continues the transferred reasoning, closes thinking itself and
    then answers. Nothing is appended after the prefix: no closing tag, stop
    instruction or answer cue.
    """
    validate_text(question)
    validate_text(prefix)
    if not spec.family.startswith("qwen"):
        raise ValueError("수신 free generation은 Qwen 계열 thinking 템플릿만 지원합니다")
    if not prefix.strip():
        raise ValueError("free generation에 빈 prefix를 넣을 수 없습니다")
    base = tokenizer.apply_chat_template(
        [{"role": "user", "content": question}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=True,
    )
    if spec.closing in base[-64:]:
        raise ValueError("Qwen thinking ON 템플릿이 닫힌 thinking 블록으로 끝납니다")
    opening = spec.opening + "\n"
    if not base.endswith(opening):
        base += opening
    return base + prefix


def parse_continuation(ids, tokenizer, spec):
    """Split a free-generation output into the continued thought and the answer.

    The output starts inside the open thinking block, so there is no opening tag
    to find. An empty continuation (the receiver closes thinking at once) is valid.
    """
    closing = tokenizer.encode(spec.closing, add_special_tokens=False)
    end = find_sequence(ids, closing)
    if end < 0:
        text = tokenizer.decode(ids, skip_special_tokens=False)
        return {"status": "unclosed", "ids": ids, "text": text, "answer_text": ""}
    text = tokenizer.decode(ids[:end], skip_special_tokens=False)
    if any(x in text for x in CONTROL_MARKERS):
        return {"status": "invalid_trace", "ids": ids[:end], "text": text, "answer_text": ""}
    return {
        "status": "complete",
        "ids": ids[:end],
        "text": text,
        "answer_text": tokenizer.decode(ids[end + len(closing):], skip_special_tokens=True),
        "answer_raw_text": tokenizer.decode(ids[end + len(closing):], skip_special_tokens=False),
    }


def find_sequence(ids, needle, start=0):
    for i in range(start, len(ids) - len(needle) + 1):
        if ids[i : i + len(needle)] == needle:
            return i
    return -1


def parse_trace(ids, tokenizer, spec, prompt, allow_partial=False, *, allow_empty=False):
    """원래 생성된 토큰열에서 trace만 추출한다. 최종 답변을 절대로 포함하지 않는다."""
    opening = tokenizer.encode(spec.opening, add_special_tokens=False)
    closing = tokenizer.encode(spec.closing, add_special_tokens=False)
    # Qwen3.5는 여는 태그가 프롬프트에, Qwen3/Gemma4는 생성 결과에 있다.
    if prompt.rstrip().endswith(spec.opening.rstrip()):
        start = 0
    else:
        position = find_sequence(ids, opening)
        if position < 0:
            return {"status": "missing_open", "ids": [], "text": "", "answer_text": ""}
        start = position + len(opening)
        if tokenizer.decode(ids[:position], skip_special_tokens=False).strip():
            return {"status": "unexpected_before_think", "ids": [], "text": "", "answer_text": ""}
    end = find_sequence(ids, closing, start)
    if end < 0:
        trace_ids = ids[start:] if allow_partial else []
        partial_text = tokenizer.decode(trace_ids, skip_special_tokens=False)
        if allow_partial and (
            not partial_text.strip() or any(x in partial_text for x in CONTROL_MARKERS)
        ):
            # 미완결 partial 중 비어 있거나 제어 토큰이 있는 경우는 완결 후 발견되는
            # invalid_trace와 명확히 구분한다. runner/audit에서 원인 추적에 활용.
            return {"status": "partial_invalid", "ids": [], "text": partial_text, "answer_text": ""}
        return {
            "status": "partial" if allow_partial else "unclosed",
            "ids": trace_ids,
            "text": partial_text,
            "answer_text": "",
        }
    trace_ids = ids[start:end]
    text = tokenizer.decode(trace_ids, skip_special_tokens=False)
    if not text.strip() and allow_empty:
        return {
            "status": "empty", "ids": trace_ids, "text": text,
            "answer_text": tokenizer.decode(ids[end + len(closing) :], skip_special_tokens=True),
            "answer_raw_text": tokenizer.decode(ids[end + len(closing) :], skip_special_tokens=False),
        }
    if not text.strip() or any(x in text for x in CONTROL_MARKERS):
        return {"status": "invalid_trace", "ids": [], "text": text, "answer_text": ""}
    return {
        "status": "complete",
        "ids": trace_ids,
        "text": text,
        "answer_text": tokenizer.decode(ids[end + len(closing) :], skip_special_tokens=True),
        "answer_raw_text": tokenizer.decode(ids[end + len(closing) :], skip_special_tokens=False),
    }


def _sentence_budget_count(ids, tokenizer, requested, text):
    """Find an exact sentence ending without exceeding original-token budget."""
    count = requested
    prefix = tokenizer.decode(ids[:count], skip_special_tokens=False)
    while count and ("\ufffd" in prefix or not text.startswith(prefix)):
        count -= 1
        prefix = tokenizer.decode(ids[:count], skip_special_tokens=False)
    if not prefix.strip():
        raise ValueError("출력 예산 안에 비어 있지 않은 유효한 부분 trace가 없습니다")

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
        or not math.isfinite(ratio) or not 0 < ratio <= 1 or not ids
    ):
        raise ValueError("절단할 trace와 0 < ratio <= 1이 필요합니다")
    requested = max(1, math.floor(len(ids) * ratio))
    if boundary in BOUNDED_BOUNDARIES:
        requested = math.floor(len(ids) * ratio)
        if requested < 1:
            raise ValueError("부분 trace의 출력 예산이 한 토큰보다 작습니다")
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
        raise ValueError("절단 결과가 비었습니다")
    validate_text(prefix)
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


def extract_answer(text):
    matches = re.findall(r"<answer>(.*?)</answer>", text, flags=re.S)
    if len(matches) != 1 or not matches[0].strip():
        return None
    return matches[0].strip()


def score(answer, gold, kind):
    if kind == "olympiad":
        return None
    if answer is None:
        return False
    if kind == "integer":
        if not re.fullmatch(r"[+-]?\d+", answer.strip()):
            return False
        return int(answer) == int(gold)
    if kind == "number":
        try:
            return Decimal(answer.replace(",", "")) == Decimal(str(gold).replace(",", ""))
        except InvalidOperation:
            return False
    if kind == "choice":
        return answer.strip().strip("()").upper() == str(gold).strip("()").upper()
    if kind == "exact":
        return " ".join(answer.lower().split()) == " ".join(str(gold).lower().split())
    raise ValueError(f"지원하지 않는 채점 형식: {kind}")


def detect_repetition(text, min_span=20, min_count=3):
    """긴 구간의 비정상적 반복 루프를 탐지한다.

    단어·짧은 표현의 자연스러운 재등장(< min_span 문자)은 무시한다.
    한계: 의미상 정상적인 반복 구조도 탐지될 수 있다. 탐지 여부는 검토 신호이며
    반복 루프의 확정 판정이 아니다.
    """
    n = len(text)
    if n < min_span * min_count:
        return {"detected": False, "start_char": None, "count": 0, "ratio": 0.0, "span": ""}

    best = {"count": 0, "span": "", "start": None}
    for span_len in (100, 75, 50, 30, min_span):
        if span_len * min_count > n:
            continue
        step = max(1, span_len // 2)
        for i in range(0, n - span_len + 1, step):
            cand = text[i : i + span_len]
            count, pos = 0, 0
            while True:
                pos = text.find(cand, pos)
                if pos == -1:
                    break
                count += 1
                pos += span_len  # 비중복 카운트
            if count >= min_count and count > best["count"]:
                first = text.find(cand)
                second = text.find(cand, first + span_len)
                best = {"count": count, "span": cand, "start": second}
        if best["count"] >= min_count:
            break  # 긴 구간에서 먼저 탐지되면 짧은 구간 검사 생략

    if best["count"] >= min_count:
        return {
            "detected": True,
            "start_char": best["start"],
            "count": best["count"],
            "ratio": round(min(best["count"] * len(best["span"]) / n, 1.0), 4),
            "span": best["span"][:200],
        }
    return {"detected": False, "start_char": None, "count": 0, "ratio": 0.0, "span": ""}


def output_audit(text, *, repetition_text=None):
    answer = extract_answer(text)
    tags = any(m in text for m in CONTROL_MARKERS[:5])
    remainder = re.sub(r"<answer>.*?</answer>", "", text, flags=re.S).strip()
    rep = detect_repetition(text if repetition_text is None else repetition_text)
    return {
        "answer": answer,
        "reasoning_marker_generated": tags,
        "extra_text_outside_answer": bool(remainder),
        "answer_format_valid": answer is not None,
        "strict_answer_only": answer is not None and not tags and not remainder,
        "repetition_detected": rep["detected"],
        "repetition_start_char": rep["start_char"],
        "repetition_count": rep["count"],
        "repetition_ratio": rep["ratio"],
        "max_repeated_span": rep["span"],
    }


def exposure_flag(prefix, gold, kind):
    from .exposure import exposure_audit

    return exposure_audit(prefix, gold, kind)["gold_surface_match"]


def evaluate_output(output, item, thinking_off=True, strict=False):
    from .contracts import answer_value_valid

    text = output["text"]
    if strict:
        text = answer_suffix_text(output.get("answer_raw_text", output["raw_text"]))
    audit = output_audit(text, repetition_text=output["raw_text"])
    if thinking_off and any(
        tag in output["raw_text"]
        for tag in ("<think>", "</think>", "<|channel>", "<channel|>", "<|think|>")
    ):
        audit["reasoning_marker_generated"] = True
        audit["strict_answer_only"] = False
    value_valid = answer_value_valid(audit["answer"], item)
    contract_valid = (
        audit["strict_answer_only"] and value_valid and output.get("finish_reason") != "length"
    )
    correct = score(audit["answer"], item["answer"], item["kind"])
    if strict and not contract_valid and correct is not None:
        correct = False
    return {
        **audit,
        "answer_value_valid": value_valid,
        "output_contract_valid": contract_valid,
        "over_1000_tokens": (output.get("output_tokens") or 0) > 1000,
        "answer_completed": contract_valid if strict else (
            audit["answer_format_valid"] and output.get("finish_reason") != "length"
        ),
        "correct": correct,
        "requires_official_grading": item["kind"] == "olympiad",
    }


def answer_suffix_text(raw):
    """Remove terminal EOS markers only; preserve unexpected thinking/control tags."""
    return re.sub(r"(?:\s*(?:<\|im_end\|>|<\|endoftext\|>|<eos>|<turn\|>))+\s*$", "", raw)
