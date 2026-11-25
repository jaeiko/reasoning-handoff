import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from handoff import controlled
from handoff.backend import MockBackend, MockTokenizer
from handoff.core import atomic_json, digest, read_json
from handoff.data import load_items
from handoff.exposure import first_appearance
from handoff.report import summarize
from handoff.runner import run
from handoff_analysis.compare import common_table, compare, outcome, stability

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "tests/fixtures/synthetic.jsonl"


class ComparisonTests(unittest.TestCase):
    def test_intersection_across_three_groups_and_all_seeds(self):
        pairs = {(i, s) for i in "abc" for s in (1, 2)}
        groups = [{p: {"outcome": "correct"} for p in pairs} for _ in range(3)]
        groups[1]["a", 2]["reviewed_clean"] = "exposed"
        groups[2]["b", 1]["reviewed_clean"] = "uncertain"
        groups[2]["c", 2]["outcome"] = "incorrect"
        table = common_table(groups, pairs, ["reviewed_clean"], {1, 2}, {})["reviewed_clean"]
        self.assertEqual(table["included_item_ids"], ["c"])
        self.assertEqual(table["accuracy_by_group"], [1, 1, .5])
        self.assertEqual(table["paired_vs_first"][1]["mean"], -.5)
        groups[0]["a", 1]["outcome"] = "missing"
        table = common_table(groups, pairs, ["valid"], {1, 2}, {})["valid"]
        self.assertFalse(table["complete"])
        self.assertEqual(table["accuracy_by_group"], [None] * 3)

    def test_subset_is_frozen_before_generation(self):
        items = [{"id": str(i), "dataset": "mmlupro"} for i in range(7)]
        selected = controlled.pilot_items(items, 3)
        self.assertEqual(len(selected), 3)
        self.assertEqual(selected, controlled.pilot_items(items[::-1], 3))

    def test_failure_classification_keeps_protocol_and_answer_errors_distinct(self):
        self.assertEqual(outcome(None, {}, None), "missing")
        self.assertEqual(outcome({"status": "invalid_source"}, {}, None), "invalid_source")
        self.assertEqual(outcome({"status": "unavailable", "error": {"type": "ContextBudgetError"}},
                                 {}, None), "context_limit")
        case = {"status": "quality_failure", "condition": {}, "quality_flags": [],
                "stages": [{"name": "receiver_solve", "generation": {"finish_reason": "length"}}],
                "answer_evaluation": {"output_contract_valid": False, "correct": False}}
        self.assertEqual(outcome(case, {}, None), "receiver_length_limit")
        case["stages"][0]["generation"]["finish_reason"] = "eos"
        self.assertEqual(outcome(case, {}, None), "invalid_answer")

    def test_first_appearance_uses_full_donor_tokens_and_evidence_strength(self):
        tokenizer = MockTokenizer()
        text = "검토 (B) is tentative. Final answer: B. Check."
        ids = tokenizer.encode(text)
        result = first_appearance({"text": text, "ids": ids}, tokenizer, "B", "choice")
        for field, matched in (("surface", "(B)"), ("selection_candidate", "answer: B")):
            n = len(tokenizer.encode(text[:text.index(matched) + len(matched)]))
            self.assertEqual(result[field]["tokens"], n)
            self.assertEqual(result[field]["fraction"], n / len(ids))

    def test_entropy_requires_the_same_prefix(self):
        rows = {("a", i): {"answer": a, "prefix_digest": "fixed"} for i, a in enumerate("ABAB")}
        values = stability(rows, ["a"], range(4))["per_item"]["a"]
        self.assertEqual((values["entropy_bits"], values["agreement"]), (1., .5))
        rows["a", 3]["prefix_digest"] = "changed"
        with self.assertRaises(ValueError):
            stability(rows, ["a"], range(4))

    def test_legacy_solo_and_reviewed_multicondition_report(self):
        from handoff_analysis.prompts import inspect

        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            directory = Path(tmp) / "run"
            run(ROOT / "configs/pilot_qwen3_4b_8b_v2.json", DATA, directory, "mock", "all")
            prompts = inspect(directory)
            self_cases = [g for g in prompts["groups"] if g["kind"] == "self"]
            self.assertTrue(self_cases)
            for group in self_cases:
                self.assertEqual(group["counts"]["self_50_with_saved_request"], 2)
            donor = next(e for e in prompts["examples"] if e["kind"] == "handoff" and e["role"] == "donor")
            self.assertEqual(donor["prompt"], read_json(directory / donor["record_file"])["prompt"])
            summarize(directory, allow_synthetic=True)
            groups = read_json(directory / "summary.json")["groups"]
            self.assertTrue(all(g["accuracy_excluding_gold_surface_match"] is None
                                for g in groups if g["condition"].startswith("solo")))
            selectors = [{"condition": "solo_off", "receiver": "qwen3_8b"}] + [
                {"condition": "handoff", "receiver": "qwen3_8b", "ratio": r} for r in (.25, .5)]
            template = Path(tmp) / "review.jsonl"
            result = compare(directory, selectors, template=template, allow_synthetic=True)
            self.assertTrue(result["synthetic"])
            self.assertEqual(result["common_cohorts"]["reviewed_clean"]["n_questions"], 0)
            labels = [json.loads(line) for line in template.read_text().splitlines()]
            for row in labels:
                row.update(decision="exposed" if row["item_id"] == "synthetic/1" else "clean",
                           reason="synthetic label")
            template.write_text("".join(json.dumps(r) + "\n" for r in labels))
            report = compare(directory, selectors, review=template, allow_synthetic=True)
            cohort = report["common_cohorts"]["reviewed_clean"]
            self.assertEqual(cohort["included_item_ids"], ["synthetic/2"])
            self.assertEqual(cohort["accuracy_by_group"], [0.] * 3)

    def test_controlled_fixed_donor_and_length_matched_control_end_to_end(self):
        from handoff_analysis.prompts import inspect

        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            root = Path(tmp)
            items = [{**i, "dataset": "mmlupro"} for i in load_items(DATA)]
            (root / "mmlupro.jsonl").write_text("".join(json.dumps(i) + "\n" for i in items))
            atomic_json(root / "mmlupro.jsonl.meta.json", {"content_sha256": digest(items)})
            cfg = read_json(ROOT / "configs/controlled_qwen3_v4.json")
            cfg.update(seeds=[17, 29], full_thinking_tokens=128, receiver_budgets=[0, 64],
                       ratios=[.5], online_datasets=[])
            atomic_json(root / "cfg.json", cfg)
            dest = root / "run"
            plan = controlled.prepare(root, root / "cfg.json", dest, purpose="canary",
                                      datasets=["mmlupro"], counts={"mmlupro": 2}, pilot_donor_seed=31, pilot_limit=2)
            original = MockBackend.generate

            def generate(model, prompt, *args, **kwargs):
                result = original(model, prompt, *args, **kwargs)
                if "repeats the letter B?" in prompt:
                    for field in ("text", "raw_text"):
                        result[field] = result[field].replace("First", "Start")
                    result["ids"] = model.tokenizer.encode(result["raw_text"])
                return result

            with patch.object(MockBackend, "generate", generate):
                result = controlled.run(dest, "mock")
            self.assertTrue(result["complete"] and result["integrity_ok"])
            self.assertEqual(result["statuses"], {"completed": len(plan["cases"])})
            donor = next(e for e in inspect(dest)["examples"]
                         if e["kind"] == "offline_unrelated" and e["role"] == "donor")
            self.assertNotEqual(donor["item_id"], donor["request_item_id"])
            self.assertEqual(donor["request_seed"], 31)
            journal = controlled.Journal(dest, plan, "mock")
            sources = set()
            for case in plan["cases"]:
                if case["kind"] == "offline_unrelated":
                    row = journal.get(case)
                    self.assertNotEqual(case["item_id"], row["source_reference"]["condition"]["item_id"])
                    self.assertEqual(row["prefix"]["tokens"], row["prefix"]["matched_target_tokens"])
                if case["kind"] == "offline_trace" and case["receiver"] == "qwen3_8b" and case["item_id"] == items[0]["id"]:
                    row = journal.get(case)
                    sources.add((row["transferred_text"], row["source_reference"]["record_digest"]))
            self.assertEqual(len(sources), 1)
            selectors = [{"kind": k, "receiver": "qwen3_8b", "receiver_budget": 0}
                         for k in ("offline_self", "offline_trace", "offline_unrelated")]
            output = compare(dest, selectors, allow_synthetic=True)
            self.assertEqual(output["common_cohorts"]["valid"]["n_item_seeds"], 4)
            self.assertEqual(output["common_cohorts"]["valid"]["entropy_difference_vs_first_bits"], [0., 0.])
