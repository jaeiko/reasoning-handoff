"""Gold-independent answer domains and finite token grammars for protocol v2."""

from __future__ import annotations

import re


def choice_labels(item):
    """Read the displayed labels, never the gold answer or solution metadata."""
    labels = re.findall(r"(?m)^\(([A-Z]|[0-9]{1,2})\)\s+\S", item.get("question", ""))
    if not labels or len(labels) != len(set(labels)):
        raise ValueError("선택지 라벨을 질문에서 유일하게 읽을 수 없습니다")
    return labels


def answer_domain(item):
    if item["kind"] == "choice":
        return {"kind": "choice", "labels": choice_labels(item)}
    if item["kind"] == "integer" and item.get("dataset", "").startswith("aime"):
        # AIME's public task definition, independent of this question's gold.
        return {"kind": "integer_range", "minimum": 0, "maximum": 999}
    raise ValueError("finite 답변 정책은 선택지 문제와 AIME(0~999)에서 지원합니다")


def domain_values(domain):
    if domain["kind"] == "choice":
        return domain["labels"]
    return [str(n) for n in range(domain["minimum"], domain["maximum"] + 1)]


def answer_value_valid(answer, item):
    if answer is None:
        return False
    if item["kind"] == "choice":
        if "question" not in item:
            return bool(re.fullmatch(r"[A-Z]|[0-9]{1,2}", answer))
        return answer in choice_labels(item)
    if item["kind"] == "integer":
        if not re.fullmatch(r"[+-]?\d+", answer):
            return False
        return not item.get("dataset", "").startswith("aime") or 0 <= int(answer) <= 999
    if item["kind"] == "number":
        return bool(re.fullmatch(r"[+-]?(?:\d[\d,]*(?:\.\d*)?|\.\d+)", answer))
    return bool(answer.strip())


def constraint_metadata(domain, thinking):
    return {"version": 1, "policy": "finite", "domain": domain,
            "activation": "after_think" if thinking else "immediate"}


class FiniteAnswerGrammar:
    """Single-sequence grammar; ON remains free until the model closes thinking.

    The answer label is sampled from model logits. This class only limits the
    legal output syntax/domain; it does not force a gold label, insert a closing
    thinking token, rewrite output, or retry failed requests.
    """

    def __init__(self, tokenizer, domain, input_length, closing_ids, thinking):
        self.input_length = input_length
        self.closing_ids = closing_ids
        self.start = None if thinking else input_length
        self.trie = {}
        self.max_answer_tokens = 0
        for value in domain_values(domain):
            text = "<answer>" + value + "</answer>"
            ids = tokenizer.encode(text, add_special_tokens=False)
            if not ids or tokenizer.decode(ids, skip_special_tokens=False) != text:
                raise ValueError("답변 문법의 토큰 인코딩이 왕복 일치하지 않습니다")
            self.max_answer_tokens = max(self.max_answer_tokens, len(ids))
            node = self.trie
            for token in ids:
                node = node.setdefault(token, {})
            node[None] = True

    def node(self, input_ids):
        if input_ids.shape[0] != 1:
            raise ValueError("답변 제약은 단일 시퀀스 생성만 지원합니다")
        length = input_ids.shape[-1]
        if self.start is None:
            # Copy only the closing-token-sized tail, not the entire long trace.
            if length < self.input_length + len(self.closing_ids):
                return None
            if input_ids[0, -len(self.closing_ids):].tolist() != self.closing_ids:
                return None
            self.start = length
        node = self.trie
        for token in input_ids[0, self.start:].tolist():
            if token not in node:
                raise RuntimeError("실제 생성 토큰이 답변 문법에서 벗어났습니다")
            node = node[token]
        return node

    def __call__(self, input_ids, scores):
        node = self.node(input_ids)
        if node is None:
            return scores
        allowed = [token for token in node if token is not None]
        if not allowed or any(token >= scores.shape[-1] or token < 0 for token in allowed):
            raise RuntimeError("답변 문법에 허용된 다음 토큰이 없습니다")
        masked = scores.new_full(scores.shape, float("-inf"))
        masked[:, allowed] = scores[:, allowed]
        return masked

    def completed(self, input_ids):
        node = self.node(input_ids)
        return node is not None and None in node
