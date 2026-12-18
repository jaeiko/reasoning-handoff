import math

import pytest
import vllm_speed as vs


def linear_engine(pre0, pre1, t0, t1):
    """A fake engine: prefill and per-token decode time both grow linearly with context."""
    def prefill(c):
        return pre0 + pre1 * c

    def tpot(c):
        return t0 + t1 * c

    def run(ids, n):
        c = len(ids)
        return prefill(c) + sum(tpot(k) for k in range(c + 1, c + n))

    return run, prefill, tpot


def test_prompt_ids_has_exact_length():
    assert vs.prompt_ids([1, 2, 3], 7) == [1, 2, 3, 1, 2, 3, 1]
    assert len(vs.prompt_ids([5], 38912)) == 38912
    with pytest.raises(ValueError):
        vs.prompt_ids([], 3)


def test_summarize_uses_medians_and_places_decode_mid_window():
    p = vs.summarize(1024, [0.1, 0.3, 0.2], [2.2, 2.0, 2.6], 100)
    assert p['prefill_seconds'] == 0.2 and p['total_seconds'] == 2.2
    assert math.isclose(p['decode_seconds_per_token'], 0.02)
    assert p['decode_context'] == 1024 + 50.5


def test_predict_matches_a_brute_force_sum():
    run, prefill, tpot = linear_engine(0.05, 2e-5, 0.012, 3e-7)
    curve, _ = vs.measure(run, [7, 8, 9], [16, 1024, 4096, 16384, 38912], 256, 1, None)
    # exact inside the measured range (decode contexts 144.5 .. 39040.5)
    for prompt, n in [(200, 1), (200, 2), (500, 8000), (9000, 20000), (30000, 9000)]:
        exact = prefill(prompt) + sum(tpot(k) for k in range(prompt + 1, prompt + n))
        assert math.isclose(vs.predict(curve, prompt, n), exact, rel_tol=1e-9), (prompt, n)


def test_measure_validation_is_exact_on_a_linear_engine():
    run, _, _ = linear_engine(0.03, 1e-5, 0.02, 1e-7)
    curve, check = vs.measure(run, [1, 2], [16, 2048, 8192, 32768], 128, 2, (512, 16384))
    assert [p['context'] for p in curve] == [16, 2048, 8192, 32768]
    assert abs(check['relative_error']) < 1e-9


def test_predict_is_flat_beyond_the_measured_range():
    curve = [vs.summarize(16, [0.1], [1.1], 100), vs.summarize(1024, [0.2], [1.2], 100)]
    # beyond the last point the per-token time stays at the last measured value (0.01 s)
    assert math.isclose(vs.predict(curve, 5000, 11), 0.2 + 10 * 0.01)
    with pytest.raises(ValueError):
        vs.predict(curve, 10, 0)


def test_measure_refuses_contexts_past_the_limit():
    run, _, _ = linear_engine(0, 0, 0.01, 0)
    with pytest.raises(ValueError):
        vs.measure(run, [1], [40800], 256, 1, None)
