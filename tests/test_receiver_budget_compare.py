import json
import runpy
from pathlib import Path

from handoff.report import summarize
from handoff.runner import run

ROOT = Path(__file__).parents[1]
COMPARE = runpy.run_path(str(ROOT / "scripts/compare_receiver_budget.py"))


def test_completed_stats_keeps_only_completed_well_formed_responses():
    records = [
        {"status": "completed", "evaluation": {"answer_format_valid": True, "correct": True}},
        {"status": "completed", "evaluation": {"answer_format_valid": True, "correct": False}},
        {"status": "completed", "evaluation": {"answer_format_valid": False, "correct": False}},
        {"status": "invalid_source", "evaluation": {"correct": False}},
    ]
    assert COMPARE["completed_stats"](records) == (0.5, 2)
    assert COMPARE["completed_stats"](records[2:]) == (None, 0)
    assert COMPARE["completed_stats"]([]) == (None, 0)


def test_receiver_budget_comparison_preserves_traces_counts_and_summary_statistics(tmp_path):
    directories = []
    for budget in (512, 1024):
        config = json.loads((ROOT / "configs/pilot_qwen35.json").read_text())
        config["receiver_max_new_tokens"] = budget
        path = tmp_path / f"config-{budget}.json"
        path.write_text(json.dumps(config))
        directory = tmp_path / f"run-{budget}"
        run(path, ROOT / "tests/fixtures/synthetic.jsonl", directory, "mock", "all")
        summarize(directory, True)
        directories.append(directory)
    result = COMPARE["compare"](*directories)
    assert result["groups_matched"] == 14
    assert result["groups_only_a"] == result["groups_only_b"] == 0
    assert result["config_differences"] == {"receiver_max_new_tokens": {"a": 512, "b": 1024}}
    assert result["trace_verification"]["all_match"]
    assert result["trace_verification"]["pairs"] == 4
    for group in result["comparison"]:
        assert group["accuracy_512"] == group["accuracy_1024"] == 0.5
        assert group["completed_accuracy_512"] == group["completed_accuracy_1024"] == 0.5
        assert group["completed_n_512"] == group["completed_n_1024"] == 2
        assert group["mean_output_tokens_512"] == group["mean_output_tokens_1024"]
