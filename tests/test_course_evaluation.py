import unittest

from evaluate_courses import known_rank, retrieval_metrics
from score_course_review import score


class EvaluationTests(unittest.TestCase):
    def test_known_evidence_uses_source_and_page(self):
        evidence = [{"path": "a.pdf", "unit_type": "page", "unit_number": 4}]
        hits = [{"relative_path": "a.pdf", "unit_type": "page", "unit_number": 3},
                {"relative_path": "a.pdf", "unit_type": "page", "unit_number": 4}]
        self.assertEqual(known_rank(hits, evidence), 2)
        self.assertIsNone(known_rank(hits[:1], evidence))

    def test_known_hit_and_reciprocal_rank_do_not_claim_full_recall(self):
        metrics = retrieval_metrics([{"known_evidence_rank": 1}, {"known_evidence_rank": 4}, {"known_evidence_rank": None}])
        self.assertAlmostEqual(metrics["known_evidence_hit_at_5"], 2 / 3)
        self.assertAlmostEqual(metrics["known_evidence_mrr_at_5"], 1.25 / 3)

    def test_ungraded_answers_are_excluded(self):
        result = score([{"id": "a", "correctness_0_1_2": "2"}, {"id": "b", "correctness_0_1_2": ""}])
        self.assertEqual(result["graded_answers"], 1)
        self.assertEqual(result["ungraded_answers"], 1)
        self.assertEqual(result["mean_score_out_of_2"], 2)
        with self.assertRaises(ValueError):
            score([{"id": "a", "correctness_0_1_2": "3"}])
        self.assertEqual(score([{"id": "a", "correctness_0_1_2": "2", "citation_support": "fully"}])["citation_support_counts"]["fully"], 1)


if __name__ == "__main__":
    unittest.main()
