"""Offline unit tests for evaluation metrics, templates, and result artifacts."""
import json
import tempfile
import unittest
from pathlib import Path

from evaluation.common import load_jsonl, set_prf, token_f1, write_result
from evaluation.metrics import evidence_metrics, is_abstention
from evaluation.report import refresh_report


class EvaluationFrameworkTests(unittest.TestCase):
    def test_metric_helpers(self):
        self.assertEqual(token_f1("June 10", "June 10"), (1.0, 1.0, 1.0))
        self.assertEqual(set_prf(["Mina owns task A"], ["Mina owns task A", "Omar owns task B"]), (1.0, 0.5, 2 / 3))
        precision, recall, hits = evidence_metrics(
            "Rina sends checklist by June 2.\n\nLaunch is June 10.",
            ["Rina sends checklist by June 2.", "Launch is June 10."],
        )
        self.assertEqual(precision, 1.0)
        self.assertEqual(recall, 1.0)
        self.assertEqual(len(hits), 2)
        self.assertTrue(is_abstention("I could not find this information in the meeting transcript."))
        self.assertFalse(is_abstention("The meeting launch is June 10."))

    def test_sample_rag_cases_cover_required_question_types_and_verified_refs(self):
        cases = load_jsonl("evaluation/datasets/rag_cases.jsonl")
        self.assertEqual(
            {row["question_type"] for row in cases},
            {"simple", "compound", "paraphrased", "unanswerable"},
        )
        self.assertTrue(all(row["reference_verified"] is True for row in cases))
        self.assertTrue(any(row["answerable"] is False for row in cases))

    def test_result_formats_and_empty_report_do_not_invent_metrics(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            empty_report = refresh_report(root)
            self.assertIn("No evaluation runs", empty_report.read_text(encoding="utf-8"))
            result_path = write_result(
                "unit", [{"id": "case-1", "metric": 0.75}], {"metric_mean": 0.75}, root
            )
            result = json.loads(result_path.read_text(encoding="utf-8"))
            self.assertEqual(result["metrics"]["metric_mean"], 0.75)
            self.assertTrue(result_path.with_suffix(".csv").is_file())
            self.assertIn("unit", (root / "evaluation_report.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
