import hashlib
import importlib.util
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

path = (
    Path(__file__).resolve().parents[1]
    / "experiments/school_gpu_20261129/continuous_time/measure.py"
)
spec = importlib.util.spec_from_file_location("continuous_time_measure", path)
measure = importlib.util.module_from_spec(spec)
spec.loader.exec_module(measure)


class ContinuousTimeTests(TestCase):
    def setUp(self):
        self.audit = Mock()
        self.audit.ctl.thought.return_value = {"output": {"ids": [1, 2]}, "text": "1+2"}
        self.audit.packet.return_value = (0, "transfer", "the real receiver prompt")
        self.audit.study.solve.return_value = {
            "status": "completed",
            "evaluation": {"correct": False, "answer": "2"},
            "stages": [{"prompt": "the real receiver prompt", "seed": 42}],
        }
        self.audit.study.case_seed.return_value = 42
        self.audit.study.stage_counts.return_value = (50, 6)
        self.audit.study.Request.return_value = SimpleNamespace(
            active={"stages": [{"role": "donor"}]}
        )
        self.models = {}
        for i, key in enumerate(("small", "large")):
            self.models[key] = SimpleNamespace(
                device=f"cuda:{i}", torch=Mock(), spec=SimpleNamespace(key=key)
            )
        self.item = {"id": "aime2025/test/example"}
        self.ref = dict(
            ids=[1, 2],
            text_sha=hashlib.sha256(b"1+2").hexdigest(),
            prompt="the real receiver prompt",
        )
        self.job = dict(provider="small", receiver="large", budget=2, arm="off_B")

    def test_uses_both_fresh_calls_and_counts_handoff(self):
        with patch.object(
            measure.time,
            "perf_counter_ns",
            side_effect=[0, 2_000_000_000, 5_000_000_000, 11_000_000_000],
        ):
            record = measure.fresh(self.audit, self.models, self.item, {}, self.job, self.ref)
        self.audit.ctl.thought.assert_called_once()
        self.audit.study.solve.assert_called_once_with(
            self.models["large"], self.item, {}, 0, "transfer"
        )
        self.assertEqual(
            (
                record["donor_seconds"],
                record["handoff_seconds"],
                record["receiver_seconds"],
                record["seconds"],
            ),
            (2, 3, 6, 11),
        )
        self.assertEqual(record["state"], "measured")
        self.assertFalse(record["correct"])

    def test_different_donor_is_recorded_and_never_sent(self):
        self.ref["ids"] = [1, 3]
        record = measure.fresh(self.audit, self.models, self.item, {}, self.job, self.ref)
        self.assertEqual(record["state"], "different_donor_output")
        self.assertIsNone(record["seconds"])
        self.audit.study.solve.assert_not_called()

    def test_emitted_incomplete_character_is_charged_and_its_bytes_are_not_sent(self):
        self.audit.ctl.thought.return_value = dict(output={"ids": [1, 2]}, ids=[1, 2], text="x �")
        self.models["small"].tokenizer = object()
        self.audit.ctl.cut_trace.return_value = dict(tokens=1, token_ids=[1], text="x")
        self.audit.study.Request.return_value.active["stages"] = [{"output": 2}]
        self.audit.study.solve.return_value["stages"][0]["output"] = 4
        self.audit.study.stage_counts.side_effect = lambda stages: (50, sum(s["output"] for s in stages))
        self.ref.update(text_sha=measure.sha("x"), prefix_tokens=1)
        self.job["kinds"] = ["original", "preanswer"]
        row = measure.fresh(self.audit, self.models, self.item, {}, self.job, self.ref)
        self.assertEqual((row["state"], row["generated"], row["transmitted_text"]), ("measured", 6, "x"))
        self.audit.packet.assert_called_once_with(self.models["large"], self.item, "off_B", "x")

    def test_different_tokens_cannot_be_recovered_by_trimming_a_string(self):
        self.ref.update(ids=[1, 8], text_sha=measure.sha("x"), prefix_tokens=1)
        self.job["kinds"] = ["original"]
        row = measure.fresh(self.audit, self.models, self.item, {}, self.job, self.ref)
        self.assertEqual(row["state"], "different_donor_output")
        self.audit.ctl.cut_trace.assert_not_called()
        self.audit.study.solve.assert_not_called()

    def test_mismatched_prompt_is_never_sent(self):
        self.ref["prompt"] = "different"
        with self.assertRaisesRegex(ValueError, "different prompt"):
            measure.fresh(self.audit, self.models, self.item, {}, self.job, self.ref)
        self.audit.study.solve.assert_not_called()

    def test_solo_really_runs_without_donor(self):
        row = measure.fresh(
            self.audit, self.models, self.item, {}, dict(provider=None, receiver="large"), self.ref
        )
        self.audit.ctl.thought.assert_not_called()
        self.audit.study.solve.assert_called_once_with(self.models["large"], self.item, {}, "full")
        self.assertEqual(row["receiver_seconds"], row["seconds"])

    def test_mean_requires_every_planned_item_and_includes_incorrect_answers(self):
        row = {
            "state": "measured",
            "seconds": 7,
            "correct": False,
            "generated": 12,
            "input_tokens": 24,
        }
        self.assertIsNone(measure.metric([row], 2)["mean_seconds"])
        self.assertIsNone(
            measure.metric([row, {"state": "different_donor_output", "seconds": None}], 2)[
                "mean_seconds"
            ]
        )
        self.assertEqual(measure.metric([row, dict(row, seconds=11)], 2)["mean_seconds"], 9)

    def test_retry_preserves_measured_results_and_irreproducible_donors(self):
        with TemporaryDirectory() as folder, patch.object(measure, "HERE", Path(folder)):
            jobs = [dict(item=str(i), kinds=["original", "preanswer"]) for i in range(3)]
            (measure.HERE / "all-plan.json").write_text(json.dumps(dict(version=measure.VERSION, jobs=jobs)))
            def path_for(a, job):
                return measure.HERE / (job["item"] + ".json.gz")

            for i, job in enumerate(jobs):
                path_for(None, job).write_text(json.dumps(dict(
                    record_digest=str(i), job=job, version=measure.VERSION,
                    state="measured" if i == 0 else "different_donor_output",
                    donor_stages=[{"generation": {"ids": [1, i]}}])))
            self.audit.past.raw_file.side_effect = lambda path: json.loads(path.read_text())
            self.audit.study.load_models.return_value = {}
            with (patch.object(measure, "result_path", side_effect=path_for),
                  patch.object(measure, "reference", return_value=dict(ids=[1, 2], prefix_tokens=1)),
                  patch.object(measure, "fresh", return_value={"state": "measured"}),
                  patch.object(measure, "save_result") as save,
                  patch.object(measure, "summarize")):
                measure.retry_original_prefixes(self.audit, None, {str(i): {} for i in range(3)}, {"aime2025": {}})
            self.assertEqual(save.call_count, 1)
            self.assertEqual(save.call_args.args[-2:], (jobs[2], dict(state="measured", retry_of="2")))
            self.assertTrue((measure.HERE / "prefix-retry-attempts" / "2.json.gz").is_file())
