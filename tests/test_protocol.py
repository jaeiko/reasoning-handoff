import copy
import json
from pathlib import Path

import pytest

from handoff.backend import MockBackend, MockTokenizer
from handoff.core import (
    MODELS,
    cut_trace,
    detect_repetition,
    extract_answer,
    make_prompt,
    output_audit,
    parse_trace,
    question_prompt,
    score,
)
from handoff.data import load_items
from handoff.report import paired_bootstrap, summarize
from handoff.runner import evaluation, run, validate_config


ROOT = Path(__file__).parents[1]


@pytest.mark.parametrize("key", list(MODELS))
def test_closed_prefix_and_thinking_switch(key):
    spec = MODELS[key]
    tokenizer = MockBackend(spec).tokenizer
    prompt = make_prompt(tokenizer, spec, "A question", False, "A source sentence.")
    assert prompt.index("A source sentence.") < prompt.rindex(spec.closing)
    assert prompt.rstrip().endswith(spec.closing)
    if spec.family == "gemma4":
        assert "<|think|>" not in prompt
    assert make_prompt(tokenizer, spec, "A question", True) != make_prompt(
        tokenizer, spec, "A question", False
    )


@pytest.mark.parametrize("key", ["qwen35_4b", "gemma4_e2b"])
def test_only_trace_is_handed_off(key):
    spec = MODELS[key]
    backend = MockBackend(spec)
    prompt = make_prompt(backend.tokenizer, spec, "Question", True)
    output = backend.generate(prompt, 1000, 0, {})
    trace = parse_trace(output["ids"], backend.tokenizer, spec, prompt)
    assert trace["status"] == "complete"
    assert "<answer>" not in trace["text"]
    assert trace["answer_text"] == "<answer>A</answer>"
    for ratio in [0.25, 0.5, 0.75, 1.0]:
        cut = cut_trace(trace["ids"], backend.tokenizer, ratio)
        assert cut["text"] == backend.tokenizer.decode(trace["ids"][: cut["tokens"]])
        assert cut["actual_ratio"] == cut["tokens"] / len(trace["ids"])


def test_unclosed_donor_not_accepted_as_complete():
    spec = MODELS["qwen35_4b"]
    tokenizer = MockTokenizer()
    ids = tokenizer.encode("unfinished reasoning")
    assert parse_trace(ids, tokenizer, spec, "<think>\n")["status"] == "unclosed"
    assert parse_trace(ids, tokenizer, spec, "<think>\n", True)["status"] == "partial"


def test_multibyte_cut_does_not_inject_replacement_character():
    tokenizer = MockTokenizer()
    cut = cut_trace(tokenizer.encode("A한글문장"), tokenizer, 0.5, "token")
    assert "\ufffd" not in cut["text"]


def test_tags_and_gold_not_placed_in_prompt():
    item = {"question": "Which letter?", "answer": "SECRET_GOLD", "solution": "SECRET_SOLUTION"}
    assert "SECRET" not in question_prompt(item)
    with pytest.raises(ValueError):
        make_prompt(MockTokenizer(), MODELS["qwen35_4b"], "Question", False, "<think>attack")


def test_rethinking_and_extra_prose_detected():
    assert not output_audit("<think>x</think><answer>A</answer>")["strict_answer_only"]
    assert not output_audit("Let me reason. <answer>A</answer>")["strict_answer_only"]
    assert output_audit("<answer>A</answer>")["strict_answer_only"]
    assert extract_answer("<answer>A</answer><answer>B</answer>") is None


@pytest.mark.parametrize(
    "output,gold,kind,expected",
    [
        ("062", "62", "integer", True),
        ("62.0", "62", "integer", False),
        ("A or B", "A", "choice", False),
        ("(A)", "A", "choice", True),
        ("1", "1", "choice", True),
        ("1,200", "1200", "number", True),
        (None, "A", "choice", False),
        ("x/2", ["x/2"], "olympiad", None),
    ],
)
def test_scoring(output, gold, kind, expected):
    assert score(output, gold, kind) is expected


def test_paired_bootstrap_resamples_questions():
    result = paired_bootstrap([0.5, -0.5], repetitions=1000)
    assert result["n_questions"] == 2
    assert result["mean"] == 0
    assert result["ci95"] == [-0.5, 0.5]


def test_mock_pipeline_resume_online_and_summary(tmp_path):
    cfg = ROOT / "configs/pilot_qwen35.json"
    data = ROOT / "tests/fixtures/synthetic.jsonl"
    run(cfg, data, tmp_path, "mock", "all")
    records = list((tmp_path / "records").glob("*.json"))
    assert len(records) == 28  # 2問 × (4 solo + 8 cross + 2 self)
    snapshots = {p: p.stat().st_mtime_ns for p in records}
    run(cfg, data, tmp_path, "mock", "all")
    assert snapshots == {p: p.stat().st_mtime_ns for p in records}
    with pytest.raises(ValueError, match="모의 결과"):
        summarize(tmp_path)
    summarize(tmp_path, True)
    groups = json.loads((tmp_path / "summary.json").read_text())["groups"]
    assert all(g["mean_seconds"] is None for g in groups)
    assert all(
        g["paired_vs_solo_off"]["n_questions"] == 2 for g in groups if g["condition"] == "handoff"
    )
    run(cfg, data, tmp_path, "mock", "online", provider="qwen35_4b", receiver="qwen3_8b")
    assert len(list((tmp_path / "records").glob("*.json"))) == 38
    changed = json.loads(cfg.read_text())
    changed["seeds"] = [18]
    new_path = tmp_path / "changed.json"
    new_path.write_text(json.dumps(changed))
    with pytest.raises(ValueError, match="기존 실행과 다릅니다"):
        run(new_path, data, tmp_path, "mock", "all")


def test_duplicate_ids_and_config_typos_rejected(tmp_path):
    data = ROOT / "tests/fixtures/synthetic.jsonl"
    path = tmp_path / "items.jsonl"
    line = data.read_text().splitlines()[0]
    path.write_text(line + "\n" + line)
    with pytest.raises(ValueError, match="중복"):
        load_items(path)
    cfg = json.loads((ROOT / "configs/pilot_qwen35.json").read_text())
    wrong = copy.deepcopy(cfg)
    wrong["effort"] = "minimal"
    with pytest.raises(ValueError, match="설정 키"):
        validate_config(wrong)



def test_legacy_zebra_text_answers_fail_before_creating_run(tmp_path):
    item = {
        "id": "zebralogic/test/legacy",
        "dataset": "zebralogic",
        "question": "Which person?\n(A) Alice\n(B) Bob",
        "answer": "Bob",
        "kind": "choice",
    }
    data = tmp_path / "old_zebra.jsonl"
    data.write_text(json.dumps(item) + "\n")
    output = tmp_path / "run"
    with pytest.raises(ValueError, match="prepare --dataset zebralogic"):
        run(ROOT / "configs/pilot_qwen3_4b_8b_v2.json", data, output, "transformers", "all")
    assert not output.exists()
    assert load_items(data) == [item]


def test_rethinking_not_hidden_by_special_token_removal():
    output = {"text": "<answer>A</answer>", "raw_text": "<think>hidden</think><answer>A</answer>"}
    result = evaluation(output, {"answer": "A", "kind": "choice"})
    assert result["correct"]
    assert result["reasoning_marker_generated"]
    assert not result["strict_answer_only"]


def test_invalid_trace_is_counted_as_system_failure(tmp_path):
    config = json.loads((ROOT / "configs/pilot_qwen35.json").read_text())
    config["provider_max_new_tokens"] = 2
    cfg = tmp_path / "config.json"
    cfg.write_text(json.dumps(config))
    output = tmp_path / "run"
    run(cfg, ROOT / "tests/fixtures/synthetic.jsonl", output, "mock", "all")
    summarize(output, True)
    groups = json.loads((output / "summary.json").read_text())["groups"]
    for group in groups:
        if group["condition"] in ("handoff", "self"):
            assert group["invalid_source"] == 2
            assert group["accuracy"] == 0
            assert group["n_questions"] == 2


def test_missing_row_blocks_accuracy_and_repeated_seeds_not_independent(tmp_path):
    config = json.loads((ROOT / "configs/pilot_qwen35.json").read_text())
    config["seeds"] = [17, 29]
    cfg = tmp_path / "config.json"
    cfg.write_text(json.dumps(config))
    output = tmp_path / "run"
    run(cfg, ROOT / "tests/fixtures/synthetic.jsonl", output, "mock", "all")
    summarize(output, True)
    groups = json.loads((output / "summary.json").read_text())["groups"]
    for group in groups:
        if group["condition"] == "handoff":
            assert group["n_records"] == 4
            assert group["paired_vs_solo_off"]["n_questions"] == 2
    # Remove a target result, leaving its provider evidence available for audit.
    record = next(p for p in (output / "records").glob("*.json")
                  if json.loads(p.read_text())["condition"] == "handoff")
    removed = json.loads(record.read_text())
    record.unlink()
    summarize(output, True)
    groups = json.loads((output / "summary.json").read_text())["groups"]
    incomplete = [g for g in groups if not g["complete_group"]]
    assert len(incomplete) == 1
    assert incomplete[0]["condition"] == removed["condition"]
    assert incomplete[0]["accuracy"] is None


def test_surface_match_is_diagnostic_and_paired_populations_match(tmp_path):
    """Primary comparisons retain all items; filtered diagnostics match both sides."""
    cfg = ROOT / "configs/pilot_qwen35.json"
    data = ROOT / "tests/fixtures/synthetic.jsonl"
    run(cfg, data, tmp_path, "mock", "all")
    records_dir = tmp_path / "records"
    # handoff·self 조건에서 item1(gold="A", correct=True)을 노출 문항으로 표시한다.
    for p in records_dir.glob("*.json"):
        r = json.loads(p.read_text())
        if r["item_id"] == "synthetic/1" and r.get("prefix") is not None:
            r["gold_surface_match"] = True
            p.write_text(json.dumps(r))
    summarize(tmp_path, True)
    summary = json.loads((tmp_path / "summary.json").read_text())
    assert summary["summary_schema_version"] == 2
    for group in summary["groups"]:
        # 모든 그룹에 새 필드가 존재해야 한다.
        assert "gold_surface_match_count" in group
        assert "n_questions_evaluated" in group
        assert "accuracy_unfiltered" in group
        assert group["n_questions_evaluated"] == group["n_questions"]
        assert group["n_questions_excluding_gold_surface_match"] == (
            group["n_questions"] - group["gold_surface_match_count"]
        )
        cond = group["condition"]
        if cond in ("handoff", "self"):
            # item1을 노출로 표시했으므로 count=1
            assert group["gold_surface_match_count"] == 1
            assert group["accuracy"] == 0.5
            assert group["accuracy_unfiltered"] == 0.5
            assert group["accuracy_excluding_gold_surface_match"] == 0.0
            paired = group.get("paired_vs_solo_off")
            if paired is not None:
                assert paired["n_questions"] == 2
                assert paired["excluded_exposed_questions"] == 0
                assert paired["excluded_incomplete_questions"] == 0
                assert paired["baseline_accuracy"] == paired["current_accuracy"] == 0.5
                assert paired["mean"] == 0.0
                diagnostic = group["paired_excluding_gold_surface_match_vs_solo_off"]
                assert diagnostic["n_questions"] == 1
                assert diagnostic["excluded_exposed_questions"] == 1
                assert diagnostic["baseline_accuracy"] == diagnostic["current_accuracy"] == 0.0
                assert diagnostic["mean"] == 0.0
        else:
            # solo 조건에는 prefix가 없으므로 항상 0
            assert group["gold_surface_match_count"] == 0
            assert group["n_questions_evaluated"] == group["n_questions"]


def test_detect_repetition_no_loop():
    """자연스러운 긴 추론 텍스트는 반복으로 판정하지 않는다."""
    text = (
        "First, let me identify the key facts. The question asks about X. "
        "Looking at the options, A says one thing and B says another. "
        "The critical difference between A and B is the scope of the claim. "
        "Given the evidence, the correct interpretation supports option A."
    )
    result = detect_repetition(text)
    assert not result["detected"]
    assert result["count"] == 0
    assert result["span"] == ""


def test_detect_repetition_short_words_not_flagged():
    """20자 미만 짧은 표현의 반복은 탐지하지 않는다."""
    # "and the" (7자)가 여러 번 등장하지만 20자 이상 구간은 반복되지 않음
    text = "the cat and the dog, the bird and the fish, the snake and the rat"
    result = detect_repetition(text)
    assert not result["detected"]


def test_detect_repetition_loop_detected():
    """50자 이상 구간이 3회 이상 반복되면 탐지된다."""
    phrase = "Let me reconsider from the beginning. The answer should be "
    text = phrase * 5  # 약 285자, 같은 50자 구간이 5회 등장
    result = detect_repetition(text)
    assert result["detected"]
    assert result["count"] >= 3
    assert result["start_char"] is not None
    assert len(result["span"]) >= 20
    assert result["ratio"] > 0


def test_detect_repetition_start_char_points_to_second_occurrence():
    """start_char는 두 번째 등장 시작 위치여야 한다."""
    phrase = "This exact sentence appears multiple times in the output text. "
    text = "prefix " + phrase * 4
    result = detect_repetition(text)
    assert result["detected"]
    # start_char 위치부터 span과 일치하는지 확인
    assert text[result["start_char"] : result["start_char"] + 20] == result["span"][:20]


def test_output_audit_includes_repetition_fields():
    """output_audit 결과에 반복 탐지 필드 5개가 항상 포함된다."""
    result = output_audit("<answer>A</answer>")
    for field in ("repetition_detected", "repetition_start_char", "repetition_count",
                  "repetition_ratio", "max_repeated_span"):
        assert field in result, f"{field} missing from output_audit"
    assert not result["repetition_detected"]


def test_evaluation_over_1000_tokens_and_answer_completed():
    """evaluation()이 over_1000_tokens, answer_completed를 올바르게 계산한다."""
    from handoff.runner import evaluation
    item = {"answer": "A", "kind": "choice"}
    # 정상 출력: 500 토큰, stop으로 종료, 답 형식 완성
    out_ok = {"text": "<answer>A</answer>", "raw_text": "<answer>A</answer>",
               "output_tokens": 500, "finish_reason": "stop"}
    r = evaluation(out_ok, item)
    assert not r["over_1000_tokens"]
    assert r["answer_completed"]
    # 1,001 토큰, 길이 상한 도달
    out_long = {"text": "<answer>A</answer>", "raw_text": "<answer>A</answer>",
                "output_tokens": 1001, "finish_reason": "length"}
    r2 = evaluation(out_long, item)
    assert r2["over_1000_tokens"]
    assert not r2["answer_completed"]  # 길이 상한 도달 → answer_completed=False
    # output_tokens 없는 테스트 호출도 안전하게 처리
    out_bare = {"text": "<answer>A</answer>", "raw_text": "<answer>A</answer>"}
    r3 = evaluation(out_bare, item)
    assert not r3["over_1000_tokens"]
    assert r3["answer_completed"]


def test_olympiad_never_reports_unverified_scores():
    assert score(None, ["2"], "olympiad") is None
    assert score("2", ["2"], "olympiad") is None
