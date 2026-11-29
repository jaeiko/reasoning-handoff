"""CPU-only checks for failed or legitimately missing handoffs."""

from types import SimpleNamespace

import pytest

from handoff import controlled as ctl
from handoff.backend import MockTokenizer
from handoff.fixed_cuts import study as module
from handoff.fixed_cuts.cohort import CONFIG
from handoff.fixed_cuts.exposure import exposure_audit
from handoff.prefix_budget import PrefixIntegrityError


ITEM = {"id": "aime2025/fixture/0", "dataset": "aime2025", "kind": "integer",
        "question": "Find the sum.", "answer": "117"}
PROVIDER = "qwen3_4b"


@pytest.mark.parametrize("text,gold", [
    ("So 2000 - 117 = 1883 remains.", "117"),
    ("The total is 1883 - 117.", "117"),
    ("Subtracting, 500 - 062 gives the rest.", "62"),
    ("x-117", "117"),
    ("x - 117", "117"),
])
def test_fixed_cut_report_recognizes_subtraction_operands(text, gold):
    observed = exposure_audit(text, gold, "integer")
    assert observed["gold_surface_match"] and not observed["gold_selection_candidate"]
    assert module.exposure_audit is exposure_audit


@pytest.fixture
def study(tmp_path):
    model = SimpleNamespace(tokenizer=MockTokenizer())
    return module.Study(tmp_path, {"aime2025": CONFIG}, "test", {PROVIDER: model})


@pytest.mark.parametrize("error", [ctl.IntegrityError("template changed"), ValueError("bad tokenizer")])
def test_online_error_is_never_cached_as_missed_delivery(study, monkeypatch, error):
    def fail(*args):
        raise error

    monkeypatch.setattr(ctl, "thought", fail)
    with pytest.raises(type(error), match=str(error)):
        study.source(ITEM, PROVIDER, "online", 256)
    assert not list(study.root.glob("sources/*.json.gz"))


def test_offline_integrity_failure_is_retryable_while_short_cuts_are_recorded(study, monkeypatch):
    tok = study.models[PROVIDER].tokenizer
    ids = tok.encode("AB.")

    def solve(model, item, cfg, budget, clock):
        clock.ticks_us = [10, 20, 30]
        return dict(stages=[{"generation": {"ids": ids, "input_tokens": 5, "output_tokens": 3}}],
                    additional_trace={"natural_close": True, "ids": ids, "text": "AB."},
                    seconds=0.001, evaluation={"correct": True}, status="completed", flags=[])

    monkeypatch.setattr(module, "solve", solve)
    from handoff import core
    verify = core.validate_prefix_cut

    def fail_at_half(cut, original, ratio, *args, **kwargs):
        if ratio == 0.5:
            raise PrefixIntegrityError("wrong original token prefix")
        return verify(cut, original, ratio, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(core, "validate_prefix_cut", fail_at_half)
        with pytest.raises(PrefixIntegrityError, match="wrong original"):
            study.source(ITEM, PROVIDER, "offline", "full")
    assert not list(study.root.glob("sources/*.json.gz"))
    cuts = study.source(ITEM, PROVIDER, "offline", "full")["cuts"]
    assert "error" in cuts["25"]
    assert [cuts[p]["text"] for p in ("50", "75", "100")] == ["A", "AB", "AB."]
