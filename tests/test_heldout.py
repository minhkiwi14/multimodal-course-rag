"""Synthetic checks for held-out scoring; never submit held-out questions."""

import unittest
from unittest.mock import patch

from score_heldout import evidence_coverage, summarize
from validate_heldout import validate_structure


def page(n):
    return {"path": "Y1S1/CS1010/example.pdf", "unit_type": "page", "unit_number": n}


class HeldoutTests(unittest.TestCase):
    def test_evidence_groups_and_alternatives(self):
        groups = [{"alternatives": [page(1), page(3)]}, {"alternatives": [page(2)]}]
        self.assertEqual(evidence_coverage([page(3), page(2)], groups)["groups_found"], 2)
        self.assertFalse(evidence_coverage([page(1), page(1)], groups)["all_groups_found"])
        self.assertFalse(evidence_coverage([], [], 5)["all_groups_found"])

    def test_structure_and_dev_overlap(self):
        questions = {"questions": [{"id": str(i), "course": "CS1010", "question": f"Question {i}"} for i in range(12)]}
        groups = [{"alternatives": [page(1)]}, {"alternatives": [page(2)]}]
        key = {"cases": [{"id": str(i), "category": "multi_evidence", "required_evidence_groups": groups} if i < 6
                          else {"id": str(i), "category": "unanswerable"} for i in range(12)]}
        validate_structure(questions, key, {"cases": []})
        with self.assertRaises(ValueError):
            validate_structure(questions, key, {"cases": [{"question": " question 0 "}]})

    @patch("score_heldout.sha256_file", return_value="hash")
    def test_review_denominators_and_guards(self, _hash):
        key = {"cases": [{"id": "a", "category": "multi_evidence", "required_evidence_groups":
                          [{"alternatives": [page(1)]}, {"alternatives": [page(2)]}]},
                         {"id": "b", "category": "unanswerable"}, {"id": "c", "category": "unanswerable"}]}
        run = {"dataset_id": "heldout_v1", "status": "complete", "questions_sha256": "hash", "sealed_key_sha256": "hash",
               "top_k": 5, "model": "test", "cases": [{"question": {"id": "a"}, "hits": [page(1)]},
               {"question": {"id": "b"}, "hits": []}, {"question": {"id": "c"}, "hits": []}]}
        review = [{"id": "a", "multi_answer_score": "1", "unanswerable_outcome": ""},
                  {"id": "b", "multi_answer_score": "", "unanswerable_outcome": "appropriate_abstention"},
                  {"id": "c", "multi_answer_score": "", "unanswerable_outcome": ""}]
        result = summarize(run, key, review)
        self.assertEqual(result["known_group_coverage_at_5"], 0.5)
        self.assertEqual(result["known_all_groups_at_5"], 0)
        self.assertEqual(result["unanswerable_unreviewed"], 1)
        self.assertEqual(result["appropriate_abstention_rate_among_reviewed"], 1)
        run["cases"][1]["answer_error"] = "failed"
        with self.assertRaises(ValueError):
            summarize(run, key, review)
        run["model"] = None
        with self.assertRaises(ValueError):
            summarize(run, key, review)
        run["sealed_key_sha256"] = "changed"
        with self.assertRaises(ValueError):
            summarize(run, key)


if __name__ == "__main__":
    unittest.main()
