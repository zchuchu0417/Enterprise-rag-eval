import unittest

from evaluator import evaluate_search


class EvaluatorTests(unittest.TestCase):
    def test_plain_search_function_without_external_services(self):
        answers = {
            "q1": ["D09", "D01"],
            "q2": ["D02"],
            "q3": [],
        }
        calls = []
        progress = []

        def fake_search(query, top_k):
            calls.append((query, top_k))
            return answers[query]

        eval_set = (
            ("Q1", "q1", ["D01"]),
            ("Q2", "q2", ["D02"]),
            ("Q3", "q3", ["D03"]),
        )
        report = evaluate_search(
            fake_search,
            eval_set,
            top_k=3,
            k_list=(1, 3),
            on_result=lambda idx, total, row: progress.append((idx, total, row.qid)),
        )

        self.assertEqual(calls, [("q1", 3), ("q2", 3), ("q3", 3)])
        self.assertEqual(len(progress), 3)
        self.assertEqual(report.total, 3)
        self.assertEqual(report.hit_count, 2)
        self.assertEqual(report.rows[0].rank, 2)
        self.assertIsNone(report.rows[2].rank)
        self.assertEqual(report.rows[2].rank_for_csv, 999)
        self.assertAlmostEqual(report.metrics["Recall@1"], 1 / 3)
        self.assertAlmostEqual(report.metrics["Recall@3"], 2 / 3)
        self.assertAlmostEqual(report.metrics["Precision@3"], 2 / 9)
        self.assertAlmostEqual(report.metrics["MRR@3"], 0.5)

    def test_results_are_truncated_to_top_k(self):
        report = evaluate_search(
            lambda query, top_k: ["D09", "D08", "D01"],
            (("Q1", "q", ["D01"]),),
            top_k=2,
            k_list=(1, 2),
        )
        self.assertIsNone(report.rows[0].rank)
        self.assertEqual(report.hit_count, 0)

    def test_empty_eval_set(self):
        report = evaluate_search(lambda query, top_k: [], (), top_k=3)
        self.assertEqual(report.metrics, {})
        self.assertEqual(report.total, 0)
        self.assertEqual(report.hit_count, 0)


if __name__ == "__main__":
    unittest.main()
