import gzip
import importlib.util
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock

path = (Path(__file__).resolve().parents[1]
        / "experiments/school_gpu_20261129/continuous_time/online_self_cap.py")
spec = importlib.util.spec_from_file_location("online_self_cap", path)
osc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(osc)

OTHER = {"small": "large", "large": "small"}.get
TAIL = "\n" + osc.PHRASE + "\n</think>\n\n"


def rec(provider, cap, kinds, text, correct=True, seconds=10.0, digest=None):
    return dict(job=dict(item="aime2025/test/1", provider=provider, receiver=OTHER(provider),
                         cap=cap, arm="off_B", kinds=kinds),
                rec=dict(state="measured", transmitted_text=text, correct=correct, seconds=seconds,
                         generated=100, donor_seconds=seconds - 1, donor_stages=[{"d": 1}],
                         record_digest=digest or f"{provider}-{cap}-{'+'.join(kinds)}"))


class PlanTests(TestCase):
    def test_receiver_reads_its_own_text_and_pairs_with_the_other_models_handoff(self):
        rows = [rec("small", 8192, ["original", "preanswer"], "small says"),
                rec("large", 8192, ["original"], "large full"),
                rec("large", 8192, ["preanswer"], "large cut")]
        jobs, own, handoff = osc.plan(rows, OTHER)
        by = {(j["receiver"], j["role"]): j for j in jobs}
        self.assertEqual(set(by), {("small", "original"), ("small", "screened"),
                                   ("large", "original"), ("large", "screened")})
        # Control for receiver "large", screened role uses large's OWN cut text ...
        self.assertEqual(by[("large", "screened")]["own_text_sha"], osc.sha("large cut"))
        # ... and is paired with the handoff in which large RECEIVED small's text.
        self.assertEqual(by[("large", "screened")]["handoff_clock_record"],
                         "small-8192-original+preanswer")
        self.assertEqual(by[("small", "original")]["handoff_clock_record"], "large-8192-original")

    def test_duplicate_records_are_rejected(self):
        rows = [rec("small", 8192, ["original"], "a"), rec("small", 8192, ["original"], "b")]
        with self.assertRaises(ValueError):
            osc.plan(rows, OTHER)

    def test_unmeasured_or_empty_text_is_not_available(self):
        r = rec("small", 8192, ["original"], "  ")
        jobs, _, _ = osc.plan([r], OTHER)
        self.assertFalse(jobs[0]["available"])


class PromptTests(TestCase):
    def test_requires_exactly_one_sentence_then_closing_tag(self):
        osc.check_prompt("q<think>\nmine" + TAIL, "mine")
        for bad in ("q<think>\nmine\n</think>\n\n",
                    "q<think>\nmine" + TAIL.replace("</think>", ""),
                    "q<think>\nmine\n" + osc.PHRASE + TAIL):
            with self.assertRaises(ValueError):
                osc.check_prompt(bad, "mine")


class AnswerTests(TestCase):
    def test_time_is_own_donor_time_plus_answer_and_only_answer_is_generated(self):
        rows = [rec("large", 16384, ["original"], "large full", seconds=101.0)]
        jobs, own, _ = osc.plan(rows, OTHER)
        a = Mock()
        a.packet.return_value = (0, "wrapped", "q<think>\nlarge full" + TAIL)
        a.study.solve.return_value = dict(status="completed", evaluation={"correct": True, "answer": "5"},
                                          stages=[{"seed": 7}])
        a.study.case_seed.return_value = 7
        a.study.stage_counts.side_effect = [(10, 900), (1000, 9)]
        model = SimpleNamespace(torch=Mock(), device="cuda:0", spec=SimpleNamespace(key="large"))
        items = {"aime2025/test/1": {"id": "aime2025/test/1", "dataset": "aime2025"}}
        out = osc.answer(a, {"large": model}, items, {"aime2025": {}}, jobs[0], own)
        a.study.solve.assert_called_once_with(model, items["aime2025/test/1"], {}, 0, "wrapped")
        self.assertEqual(out["own_seconds"], 100.0)
        self.assertAlmostEqual(out["seconds"], 100.0 + out["answer_seconds"])
        self.assertEqual(out["generated"], 909)
        self.assertTrue(out["correct"])

    def test_changed_text_is_refused(self):
        rows = [rec("large", 16384, ["original"], "large full")]
        jobs, own, _ = osc.plan(rows, OTHER)
        own[("aime2025/test/1", "large", 16384, "original")]["rec"]["transmitted_text"] = "edited"
        with self.assertRaises(ValueError):
            osc.answer(Mock(), {}, {}, {}, jobs[0], own)


class ReportTests(TestCase):
    def test_pairs_only_measured_rows(self):
        rows = [rec("small", 8192, ["original"], "s", correct=False, seconds=50.0),
                rec("large", 8192, ["original"], "l", correct=True, seconds=60.0)]
        jobs, _, handoff = osc.plan(rows, OTHER)
        with TemporaryDirectory() as d:
            out = Path(d)
            for job in jobs:
                osc.save(out, job, dict(state="measured", correct=True, seconds=55.0, generated=10,
                                        own_seconds=54.0, answer_seconds=1.0))
            summary = osc.report(out, jobs, handoff)
        self.assertEqual(len(summary), 2)
        large = next(s for s in summary if s["receiver"] == "large")
        # Receiver "large" got small's text in the handoff (incorrect), own text control correct.
        self.assertEqual((large["handoff_correct"], large["control_correct"]), (0, 1))
        self.assertEqual(large["handoff_mean_seconds"], 50.0)


def test_phase_order_runs_same_cap_control_once_before_continuation(tmp_path):
    import sys
    sys.path.insert(0, str(path.parent))
    import school_phase_order as order
    base = tmp_path / "bidirectional-followup-integrity-v7"

    def complete(p, n):
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(dict(finished=True, rows=n)))

    for stage, n in [("aime_online", 180), ("offline_timed", 800), ("mmlupro_online_off", 420)]:
        complete(base / "stages" / stage / "status.json", n)
    folder = tmp_path / order.SELF_CAP
    folder.mkdir()
    (folder / "online_self_cap.py").write_text("")
    fixed = base / "priority-1129/stages/fixed_receiver_on/status.json"
    calls = []

    def runner(argv, cwd, **kw):
        calls.append(argv[2:4] if "online_self_cap" in argv[2] else argv[-1])
        if argv[-1] == "fixed_receiver_on":
            complete(fixed, 1400)
            return SimpleNamespace(returncode=0)
        return SimpleNamespace(returncode=3)  # a failed control must not block the queue

    order.enter(tmp_path, "ten_steps", runner)
    order.enter(tmp_path, "ten_steps", runner)
    assert calls[0][1] == "run" and calls[1] == "fixed_receiver_on" and len(calls) == 2
    assert json.loads((folder / "hook-status.json").read_bytes())["exit"] == 3
