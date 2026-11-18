import json
import math
from pathlib import Path

import pytest

from handoff.audit import audit_run
from handoff.backend import MockTokenizer
from handoff.core import cut_trace
from handoff.runner import run


ROOT = Path(__file__).parents[1]


class JoinedWhitespaceTokenizer:
    """BPE-like pieces: the space belongs to the following word, not the period."""

    def __init__(self, pieces):
        self.pieces = pieces
        self.calls = 0

    def decode(self, ids, skip_special_tokens=False):
        self.calls += 1
        return "".join(self.pieces[i] for i in ids)

    def encode(self, *args, **kwargs):
        raise AssertionError("Generated token IDs must not be replaced by re-encoding")


@pytest.mark.parametrize("ratio", [0.25, 0.5, 0.75])
def test_budget_does_not_turn_partial_bpe_trace_into_full_trace(ratio):
    tokenizer = JoinedWhitespaceTokenizer(
        ["First", ".", " sentence", ".", " Next", " steps", ".", "\n"]
    )
    ids = list(range(8))
    # Preserve the observed legacy failure for old experiment reproduction.
    assert cut_trace(ids, tokenizer, ratio, "sentence")["actual_ratio"] == 1
    cut = cut_trace(ids, tokenizer, ratio, "sentence_budget")
    assert 0 < cut["tokens"] <= math.floor(len(ids) * ratio) < len(ids)
    assert cut["token_ids"] == ids[:cut["tokens"]]
    assert cut["text"] == tokenizer.decode(cut["token_ids"])
    assert cut["text"].endswith(".")
    assert cut["boundary_fallback"] is None


def test_budget_falls_back_to_original_tokens_before_first_sentence():
    tokenizer = MockTokenizer()
    ids = tokenizer.encode("A long first sentence without an early ending.")
    cut = cut_trace(ids, tokenizer, 0.25, "sentence_budget")
    assert cut["tokens"] == math.floor(len(ids) * 0.25)
    assert cut["boundary_fallback"] == "token"
    assert cut["token_ids"] == ids[:cut["tokens"]]


def test_budget_repairs_unicode_boundary_without_exceeding_cap():
    tokenizer = MockTokenizer()
    ids = tokenizer.encode("A한글문장")
    cut = cut_trace(ids, tokenizer, 0.25, "sentence_budget")
    assert "\ufffd" not in cut["text"]
    assert cut["tokens"] <= math.floor(len(ids) * 0.25)
    assert cut["token_ids"] == ids[:cut["tokens"]]


def test_budget_rejects_impossible_nonempty_partial_and_allows_explicit_full():
    tokenizer = MockTokenizer()
    with pytest.raises(ValueError, match="한 토큰보다"):
        cut_trace([65], tokenizer, 0.25, "sentence_budget")
    cut = cut_trace([65], tokenizer, 1, "sentence_budget")
    assert cut["text"] == "A" and cut["tokens"] == 1


def test_budget_maps_only_the_latest_fitting_sentence_for_long_traces():
    tokenizer = JoinedWhitespaceTokenizer(["Word", ".", " Next", "."] * 1000)
    ids = list(range(4000))
    cut = cut_trace(ids, tokenizer, 0.25, "sentence_budget")
    assert cut["tokens"] <= 1000
    assert tokenizer.calls < 40


def test_budget_pipeline_audits_cap_and_rejects_different_policy_on_resume(tmp_path):
    config = json.loads((ROOT / "configs/pilot_qwen35.json").read_text())
    config["boundary"] = "sentence_budget"
    cfg = tmp_path / "config.json"
    cfg.write_text(json.dumps(config))
    output = tmp_path / "run"
    data = ROOT / "tests/fixtures/synthetic.jsonl"
    run(cfg, data, output, "mock", "solo")
    assert audit_run(output, require_complete=False)["ok"]

    path, row = next(
        (p, json.loads(p.read_text())) for p in (output / "records").glob("*.json")
        if json.loads(p.read_text())["condition"] == "solo_on"
    )
    row["cuts"]["0.25"]["tokens"] = len(row["trace"]["ids"])
    path.write_text(json.dumps(row))
    audit = audit_run(output, require_complete=False)
    assert "source_cut_budget" in {e["code"] for e in audit["errors"]}

    config["boundary"] = "sentence"
    cfg.write_text(json.dumps(config))
    with pytest.raises(ValueError, match="기존 실행과 다릅니다"):
        run(cfg, data, output, "mock", "solo", allow_legacy_boundary=True)
