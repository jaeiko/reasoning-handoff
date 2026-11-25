import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from handoff import controlled
from handoff.audit import audit_run
from handoff.backend import MockBackend
from handoff.core import atomic_json, digest, read_json
from handoff.data import load_items
from handoff.exposure import exposure_audit, first_appearance
from handoff.report import summarize
from handoff.runner import run
from handoff_analysis.compare import case_cost, common_table, compare
from handoff_analysis.prompts import inspect, transition_in_prompt

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "tests/fixtures/synthetic.jsonl"
MOCK_CONFIG = ROOT / "configs/pilot_qwen3_4b_8b_v2.json"


class TeamReviewTests(unittest.TestCase):
    def test_nothinking_legacy_offline_and_online(self):
        sentence = "Okay, I think I have finished thinking."
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            root = Path(tmp)
            cfg = read_json(MOCK_CONFIG)
            cfg["nothinking_baseline"] = True
            atomic_json(root / "cfg.json", cfg)
            directory = root / "run"
            run(root / "cfg.json", DATA, directory, "mock", "all")
            run(root / "cfg.json", DATA, directory, "mock", "online", both_directions=True)
            self.assertTrue(audit_run(directory)["ok"])
            summarize(directory, allow_synthetic=True)
            rows = {tuple(r["key"]): r for r in map(read_json, (directory / "records").glob("*.json"))}
            seen = set()
            for key, row in rows.items():
                if row["condition"] not in ("solo_nothinking", "online_solo_nothinking"):
                    self.assertNotIn(sentence, row.get("prompt", ""))
                    continue
                seen.add((row["condition"], row["receiver"]))
                off_key = tuple("solo_off" if part == "solo_nothinking" else part for part in key)
                off = rows[off_key]["prompt"]
                self.assertTrue(off.endswith("<think>\n\n</think>\n\n"))
                self.assertEqual(row["prompt"], off[:-len("\n</think>\n\n")] + sentence + "\n</think>\n\n")
                self.assertFalse(row.get("donor_generation") or row.get("prefix"))
            self.assertEqual(len(seen), 4)
            groups = read_json(directory / "summary.json")["groups"]
            self.assertTrue(all(g["paired_vs_solo_nothinking"] for g in groups
                                if g["condition"] in ("handoff", "online_handoff")))
            row = next(r for r in rows.values() if r["condition"] == "solo_nothinking")
            row["prompt"] = row["prompt"].replace(sentence, "")
            atomic_json(directory / "records" / (digest(row["key"]) + ".json"), row)
            self.assertFalse(audit_run(directory)["integrity_ok"])

    def test_nothinking_v4_separate_from_solo_off_and_b(self):
        from handoff.transition import report as transition_report, review_template

        sentence = "Okay, I think I have finished thinking."
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            root = Path(tmp)
            items = [{**i, "dataset": "mmlupro"} for i in load_items(DATA)]
            (root / "mmlupro.jsonl").write_text("".join(json.dumps(i) + "\n" for i in items))
            atomic_json(root / "mmlupro.jsonl.meta.json", {"content_sha256": digest(items)})
            cfg = read_json(ROOT / "configs/controlled_qwen3_v4.json")
            cfg.update(seeds=[17], full_thinking_tokens=256, receiver_budgets=[0], ratios=[.5],
                       online_budgets=[128], online_short_source_budget=128)
            atomic_json(root / "cfg.json", cfg)
            dest = root / "run"
            plan = controlled.prepare(root, root / "cfg.json", dest, purpose="canary", transition_ab=True,
                                      datasets=["mmlupro"], counts={"mmlupro": 2}, nothinking_baseline=True)
            checked = controlled.run(dest, "mock")
            self.assertTrue(checked["complete"] and checked["integrity_ok"])
            journal = controlled.Journal(dest, plan, "mock")
            samples = []
            for c in plan["cases"]:
                row = journal.get(c)
                for stage in row["stages"]:
                    self.assertEqual(stage["prompt"].count(sentence), int(c["kind"] == "solo_nothinking"))
                if c["kind"] == "solo_nothinking":
                    off = journal.get({**c, "kind": "solo"})
                    a, b = off["stages"][-1], row["stages"][-1]
                    self.assertEqual(b["prompt"], a["prompt"].replace("<think>\n\n</think>",
                                                                      "<think>\n" + sentence + "\n</think>"))
                    self.assertEqual((a["budget"], a["seed"]), (b["budget"], b["seed"]))
                    self.assertNotIn("source_reference", row)
                    self.assertNotIn("transferred_text", row)
                    samples.append(c)
            self.assertEqual(len(samples), 4)
            template = root / "reviews.jsonl"
            review_template(dest, template)
            reviews = [json.loads(line) for line in template.read_text().splitlines()]
            template.write_text("".join(json.dumps({**r, "decision": "clean", "reason": "fixture"}) + "\n" for r in reviews))
            for g in transition_report(dest, template)["groups"]:
                self.assertIn("solo_nothinking_prefill", g["clean_only"])
            old = controlled.plan_cases(cfg, items)
            self.assertFalse(any(c["kind"] == "solo_nothinking" for c in old))

    def test_numeric_surface_offsets_and_historical_rules(self):
        text = "Other values are -12, 12.5, 12e2 and 3,012. Answer: 012."
        current = exposure_audit(text, "12", "integer")
        self.assertEqual([r["text"] for r in current["evidence"]], ["012"])
        row = current["evidence"][0]
        self.assertEqual(text[row["start_char"]:row["end_char"]], "012")
        self.assertFalse(exposure_audit("Answer: 12.", "12", "integer", version=2)["gold_surface_match"])
        self.assertTrue(exposure_audit("Answer: 12.", "12", "integer")["gold_surface_match"])
        self.assertTrue(exposure_audit("Result: −1,200.25.", "-1200.25", "number")["gold_surface_match"])
        from handoff.backend import MockTokenizer
        tok = MockTokenizer()
        loc = first_appearance({"ids": tok.encode(text)}, tok, "12", "integer")
        self.assertEqual(loc["surface"]["tokens"], len(tok.encode(text[:row["end_char"]])))

    def test_numeric_surface_does_not_drop_a_spaced_sign(self):
        from handoff.backend import MockTokenizer

        tok = MockTokenizer()
        for literal in ("- 12", "− 12", "-\t12", r"-\,12", r"−\; 12"):
            with self.subTest(literal=literal):
                negative = f"Discarded root: $x = {literal}$."
                text = negative + " Final answer: $12$."
                trace = {"ids": tok.encode(text)}
                self.assertFalse(exposure_audit(negative, "12", "integer")["gold_surface_match"])
                evidence = exposure_audit(negative, "-12", "integer")["evidence"]
                self.assertEqual([entry["text"] for entry in evidence], [literal])
                current = first_appearance(trace, tok, "12", "integer")["surface"]
                historical = first_appearance(trace, tok, "12", "integer", version=3)["surface"]
                self.assertEqual(current["tokens"], len(tok.encode(text[:text.rindex("12") + 2])))
                self.assertLess(historical["tokens"], current["tokens"])
        positive = exposure_audit("Result: + 12.", "12", "integer")
        self.assertEqual([entry["text"] for entry in positive["evidence"]], ["+ 12"])

    def test_transition_is_an_appended_instruction(self):
        sentence = controlled.STOP_INSTRUCTION
        base = "question quotes " + sentence + "\nassistant\n<think>\n"
        prefix = "My trace."
        self.assertEqual(transition_in_prompt(base + prefix + "\n</think>\n\n", prefix), "tag_only")
        self.assertEqual(transition_in_prompt(base + prefix + "\n\n" + sentence + "\n</think>\n\n", prefix),
                         "stop_instruction")
        self.assertEqual(transition_in_prompt(base + sentence + "\n</think>\n\n", sentence),
                         "instruction_inside_prefix")

    def test_reviewed_cost_uses_only_common_cases_and_all_measurements(self):
        pairs = {("x", 1), ("y", 1), ("z", 1)}
        a = {key: {"outcome": "incorrect", "cost": {"input_tokens": 2, "output_tokens": 1,
                                                     "observed_pipeline_seconds": 2}} for key in pairs}
        b = {key: {"outcome": "correct", "cost": {"input_tokens": 4, "output_tokens": 2,
                                                  "observed_pipeline_seconds": None}} for key in pairs}
        b["x", 1].update(reviewed_clean="exposed", cost={"input_tokens": 200, "output_tokens": 300})
        table = common_table([a, b], pairs, ["reviewed_clean"], {1}, {})["reviewed_clean"]
        self.assertEqual(table["cost_by_group"][1]["mean_total_tokens"], 6)
        self.assertEqual(table["cost_by_group"][1]["observed_pipeline_seconds_n"], 0)
        self.assertIsNone(table["cost_by_group"][1]["mean_observed_pipeline_seconds"])
        self.assertEqual(table["cost_by_group"][0]["mean_observed_pipeline_seconds"], 2)
        self.assertEqual(table["paired_vs_first"][0]["changed_answers"]["gained"],
                         [{"item_id": i, "seed": 1} for i in ("y", "z")])

    def test_legacy_offline_cost_charges_original_solo_and_cut(self):
        source = {"generation": {"input_tokens": 100, "output_tokens": 200}, "solo_request_seconds": 4,
                  "trace_parse_seconds": .25, "cut_processing_seconds": {"0.5": .5}}
        row = {"condition": "handoff", "provider": "qwen3_4b", "item_id": "x", "seed": 1, "ratio": .5,
               "generation": {"input_tokens": 11, "output_tokens": 2},
               "handoff_processing_seconds": .25, "receiver_request_seconds": 2}
        self.assertEqual(case_cost(row, lambda c: source),
                         {"input_tokens": 111, "output_tokens": 202, "observed_pipeline_seconds": 7})
        source["generation_origin"] = {"kind": "reused_solo"}
        self.assertIsNone(case_cost(row, lambda c: source)["observed_pipeline_seconds"])

    def test_legacy_summary_omits_unmeasured_offline_times(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            directory = Path(tmp) / "run"
            run(MOCK_CONFIG, DATA, directory, "mock", "all")

            def measured(path):
                row = read_json(path)
                if row.get("condition") == "solo_on":
                    row["generation"]["generation_seconds"] = 2
                    row.update(solo_request_seconds=3, trace_parse_seconds=.1)
                elif row.get("condition") == "self":
                    row.update(handoff_processing_seconds=.1, receiver_request_seconds=1)
                return row

            with patch("handoff.report.read_json", measured):
                summarize(directory, allow_synthetic=True)
            rows = [g for g in read_json(directory / "summary.json")["groups"] if g["condition"] == "self"]
            self.assertTrue(rows)
            for row in rows:
                self.assertEqual(row["offline_uncached_time_n"], 0)
                self.assertEqual(row["offline_uncached_request_n"], 0)
                self.assertIsNone(row["mean_offline_uncached_request_seconds"])

    def test_legacy_online_early_eos_is_not_a_budget_cut(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            root = Path(tmp)
            directory = root / "run"
            cfg = read_json(MOCK_CONFIG)
            cfg["online_provider_budgets"] = [16, 32]
            atomic_json(root / "cfg.json", cfg)
            original = MockBackend.generate

            def generate(model, prompt, budget, *args, **kwargs):
                result = original(model, prompt, budget, *args, **kwargs)
                if kwargs.get("stop_think") and budget == 32:
                    ids = model.tokenizer.encode("Stopped early")
                    result.update(ids=ids, raw_text="Stopped early", text="Stopped early",
                                  output_tokens=len(ids), finish_reason="eos")
                return result

            with patch.object(MockBackend, "generate", generate):
                run(root / "cfg.json", DATA, directory, "mock", "online",
                    provider="qwen3_4b", receiver="qwen3_8b")
            groups = [{"condition": "online_solo_off"}, {"condition": "online_handoff", "budget": 16}]
            report = compare(directory, groups, allow_synthetic=True)
            self.assertGreater(report["common_cohorts"]["valid"]["cost_by_group"][1]["mean_total_tokens"], 0)
            groups[1]["budget"] = 32
            failed = compare(directory, groups, allow_synthetic=True)
            self.assertEqual(failed["groups"][1]["outcome_counts"], {"donor_early_stop": 2})
            prompt_report = inspect(directory)
            handoff = next(g for g in prompt_report["groups"] if g["kind"] == "online_handoff")
            self.assertEqual(handoff["counts"], {"planned": 4, "tag_only": 2, "no_saved_receiver_request": 2})

    def test_v4_online_transition_comparison_rejects_changed_donor(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            root = Path(tmp)
            dest = root / "run"
            items = [{**i, "dataset": "mmlupro"} for i in load_items(DATA)]
            (root / "mmlupro.jsonl").write_text("".join(json.dumps(i) + "\n" for i in items))
            atomic_json(root / "mmlupro.jsonl.meta.json", {"content_sha256": digest(items)})
            cfg = read_json(ROOT / "configs/controlled_qwen3_v4.json")
            cfg.update(seeds=[17], full_thinking_tokens=256, receiver_budgets=[0],
                       ratios=[.5], online_budgets=[128], online_short_source_budget=128)
            atomic_json(root / "cfg.json", cfg)
            controlled.prepare(root, root / "cfg.json", dest, purpose="canary", transition_ab=True,
                               datasets=["mmlupro"], counts={"mmlupro": 2})
            original = MockBackend.generate
            seen = set()

            def generate(model, prompt, *args, **kwargs):
                result = original(model, prompt, *args, **kwargs)
                if kwargs.get("stop_think"):
                    key = (model.spec.key, prompt)
                    if key in seen:
                        for field in ("text", "raw_text"):
                            result[field] = result[field].replace("First", "Start")
                        result["ids"] = model.tokenizer.encode(result["raw_text"])
                    seen.add(key)
                return result

            with patch.object(MockBackend, "generate", generate):
                controlled.run(dest, "mock")
            selectors = [{"kind": "online", "receiver": "qwen3_8b", "answer_transition": mode}
                         for mode in controlled.TRANSITION_MODES]
            report = compare(dest, selectors, allow_synthetic=True)
            self.assertEqual(report["common_cohorts"]["valid"]["excluded_questions_by_reason"],
                             {"different_source_trace": 2})
            self.assertEqual(report["common_cohorts"]["valid"]["accuracy_by_group"], [None, None])
            summary = inspect(dest)
            for g in summary["groups"]:
                if g["kind"] == "online":
                    self.assertEqual(g["counts"][g["planned_transition"]], 2)
