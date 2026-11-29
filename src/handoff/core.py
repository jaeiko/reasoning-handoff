from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from pathlib import Path

from .numeric_exposure import matching_literals


def digest(value) -> str:
    return hashlib.sha256(
        json.dumps(value, ensure_ascii=False, sort_keys=True).encode()
    ).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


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
            "qwen35_2b",
            "Qwen/Qwen3.5-2B",
            "15852e8c16360a2fea060d615a32b45270f8a8fc",
            "qwen35",
            "Qwen3_5ForConditionalGeneration",
            2274069824,
        ),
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
    ]
}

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
    if any(marker in text for marker in CONTROL_MARKERS):
        raise ValueError("문제 또는 trace에 채팅 제어 토큰이 들어 있습니다")


def question_prompt(item):
    # 정답·해설·오류 분석용 메타데이터는 프롬프트에 넣지 않는다.
    validate_text(item["question"])
    return item["question"] + "\n\nReturn your final answer as <answer>...</answer>."


def make_prompt(tokenizer, spec, question, thinking, prefix=None):
    validate_text(question)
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


def find_sequence(ids, needle, start=0):
    for i in range(start, len(ids) - len(needle) + 1):
        if ids[i : i + len(needle)] == needle:
            return i
    return -1


def parse_trace(ids, tokenizer, spec, prompt, allow_partial=False):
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
            return {"status": "invalid_trace", "ids": [], "text": partial_text, "answer_text": ""}
        return {
            "status": "partial" if allow_partial else "unclosed",
            "ids": trace_ids,
            "text": partial_text,
            "answer_text": "",
        }
    trace_ids = ids[start:end]
    text = tokenizer.decode(trace_ids, skip_special_tokens=False)
    if not text.strip() or any(x in text for x in CONTROL_MARKERS):
        return {"status": "invalid_trace", "ids": [], "text": text, "answer_text": ""}
    return {
        "status": "complete",
        "ids": trace_ids,
        "text": text,
        "answer_text": tokenizer.decode(ids[end + len(closing) :], skip_special_tokens=True),
    }


class NoUsablePrefixError(ValueError):
    """No readable prefix can be sent for this particular trace."""


def cut_trace(ids, tokenizer, ratio, boundary="sentence"):
    """가장 가까운 문장/문단 경계를 사용하며 실제 토큰 위치를 기록한다."""
    if isinstance(ratio, bool) or not isinstance(ratio, (int, float)) or not 0 < ratio <= 1:
        raise ValueError("절단할 trace와 0 < ratio <= 1이 필요합니다")
    if not ids:
        raise NoUsablePrefixError("절단할 trace가 비었습니다")
    requested = max(1, math.floor(len(ids) * ratio))
    count = requested
    text = tokenizer.decode(ids, skip_special_tokens=False)
    if boundary == "sentence" and ratio < 1:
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
    elif boundary not in ("sentence", "token"):
        raise ValueError("boundary는 sentence 또는 token이어야 합니다")
    prefix = tokenizer.decode(ids[:count], skip_special_tokens=False)
    # UTF-8 문자 중간 절단을 명시적으로 보정한다.
    while count and "\ufffd" in prefix:
        count -= 1
        prefix = tokenizer.decode(ids[:count], skip_special_tokens=False)
    if not prefix.strip():
        raise NoUsablePrefixError("절단 결과가 비었습니다")
    if not text.startswith(prefix):
        raise ValueError("전달 문자열이 원본 풀이의 앞부분과 다릅니다")
    try:
        validate_text(prefix)
    except ValueError as error:
        raise NoUsablePrefixError(str(error)) from error
    return {
        "text": prefix,
        "token_ids": ids[:count],
        "requested_ratio": ratio,
        "actual_ratio": count / len(ids),
        "tokens": count,
        "full_tokens": len(ids),
        "boundary": boundary,
    }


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


def output_audit(text):
    answer = extract_answer(text)
    tags = any(m in text for m in CONTROL_MARKERS[:5])
    remainder = re.sub(r"<answer>.*?</answer>", "", text, flags=re.S).strip()
    return {
        "answer": answer,
        "reasoning_marker_generated": tags,
        "extra_text_outside_answer": bool(remainder),
        "answer_format_valid": answer is not None,
        "strict_answer_only": answer is not None and not tags and not remainder,
    }


def exposure_flag(prefix, gold, kind):
    # 검색 신호일 뿐, 논리적 정답 노출이나 오류 존재의 자동 판정이 아니다.
    if kind in ("integer", "number"):
        return next(matching_literals(prefix, gold), None) is not None
    if kind == "choice":
        label = re.escape(str(gold).strip().strip("()"))
        return bool(re.search(r"(?:answer\s*(?:is|:)\s*\(?|\()" + label + r"\b", prefix, re.I))
    return str(gold).casefold() in prefix.casefold()
