import importlib.util
from pathlib import Path

import pytest

PATH = Path(__file__).resolve().parents[1] / "experiments/school_gpu_20261129/boundary_report/metrics.py"
spec = importlib.util.spec_from_file_location("school_metrics", PATH)
metrics = importlib.util.module_from_spec(spec)
spec.loader.exec_module(metrics)


def test_historical_end_marker_is_not_a_clock_for_last_transmitted_token():
    whole = {"output": 11, "seconds": 9}
    assert metrics.elapsed(None, 10, whole) is None
    assert metrics.elapsed(None, 11, whole) == 9
    assert metrics.elapsed([i * 100_000 for i in range(1, 12)], 10, whole) == 1
    with pytest.raises(ValueError):
        metrics.elapsed([100], 2)


@pytest.mark.parametrize("method,level", [("offline", 50), ("step", 1), ("online", 4)])
def test_early_boundary_uses_emission_time_even_if_receiver_saw_long_input(method, level):
    import json

    prefix = "Compute x + y"
    cost = {"input": 50, "output": 2, "seconds": 0.5}
    src = {"key": [method, "i", 17, "s", level if method=="online" else 10 if method == "step" else "full"], "token_us": [200_000, 500_000, 700_000, 900_000],
           "trace_tokens": 4, "full_cost": {"output": 4, "seconds": 1.3}, "record_digest": "src",
           "generated": {"ids": [1, 2, 3, 4]}, "step_points": {str(level): {"n": 2, "ref": "src", "cost": cost, "ids_hash": metrics.digest([1, 2])}},
           "cuts": {str(level): {"n": 2, "text": prefix, "cost": cost}}}
    key = ["phase", method, "i", 17, "s", "r", level, "off_B", "src"]
    receipt = json.dumps({"key": key, "original_prefix_sha": metrics.sha(prefix.encode()),
                          "result": {"action": "keep", "review": "automatic_unreviewed"}}).encode()
    pair = {"key": key, "original_record": "o", "decision_sha": metrics.sha(receipt), "action": "keep",
            "review": "automatic_unreviewed", "original_correct": True, "original_delivered": True,
            "corrected_delivered": True, "corrected_correct": True, "receiver_record": "o"}
    raw = {"key": key, "dataset": "set", "record_digest": "o", "prefix_prepared": True, "prefix_text": prefix,
           "delivered": True, "correct": True, "prefix_tokens": 2, "source_at_boundary": cost,
           "receiver_raw": {"status": "completed", "evaluation": {"correct": True}, "seconds": .7,
               "stages": [{"prompt": prefix, "generation": {"input_tokens": 120, "output_tokens": 1, "ids": [10]}}]}}
    result = metrics.fixed_metrics(pair, receipt, raw, src, None, None)
    assert result["cut"] == (metrics.metric(True, 5, 170, 2.0) if method=="online"
                             else metrics.metric(True, 3, 170, 1.2))
    assert result["original_transmitted_donor_tokens"] == 2
    assert result["original_exposure"] == "자동 미검출·검수 전"
    raw["source_at_boundary"] = src["full_cost"]
    with pytest.raises(ValueError, match="boundary"):
        metrics.fixed_metrics(pair, receipt, raw, src, None, None)


def test_missing_time_withholds_mean_and_fallback_never_gets_credit():
    row = dict(phase="judge", method="judge", dataset="a", provider="s", receiver="r", level=1, arm="off",
               original_exposure="자동 미검출·검수 전", original_delivered=True, cut_delivered=None,
               original=metrics.metric(True, 7, 20, 2))
    other = row | {"original": metrics.metric(False, 13, 20, None)}
    held = row | {"original_delivered": False, "original_exposure": "미전달", "original": None}
    total = next(r for r in metrics.summarize([row, other, held]) if r["original_exposure"] == "전체")
    assert (total["attempts"], total["measured"], total["correct"], total["generated"]) == (3, 2, 1, 10)
    assert total["timed"] == 1 and total["seconds"] is None
