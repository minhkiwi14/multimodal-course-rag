import unittest

from evidence_selection import focus_sources, limit_context_sources


class EvidenceSelectionTests(unittest.TestCase):
    def test_focuses_on_passage_matching_most_query_terms(self):
        sources = [{"number": 1, "text": "The question asks whether Maya is six feet tall and weighs at least 200 pounds; to negate it use a disjunction."},
                   {"number": 2, "text": "A lecture on symbolic arguments about unrelated birds and their ability to fly in the sky."}]
        result = focus_sources("How do you negate Maya being six feet tall and weighing at least 200 pounds?", sources)
        self.assertEqual([source["number"] for source in result], [1])

    def test_unclear_or_multiple_questions_keep_all_passages(self):
        sources = [{"number": 1, "text": "A course passage that contains several concepts but does not answer everything directly."},
                   {"number": 2, "text": "Another course passage that explains a different concept in considerable detail."}]
        self.assertEqual(focus_sources("What is alpha, and how is beta used?", sources), sources)
        self.assertEqual(focus_sources("What is quantum theory?", sources), sources)

    def test_comparison_and_respective_questions_do_not_discard_evidence(self):
        sources = [{"number": 1, "text": "MAC integrity and authentication are discussed in this long detailed passage about cryptography security."},
                   {"number": 2, "text": "Encryption provides confidentiality for data."}]
        self.assertEqual(focus_sources("What properties do MAC and encryption respectively provide?", sources), sources)
        self.assertEqual(focus_sources("How do MAC and encryption differ?", sources), sources)

    def test_simple_context_is_bounded_without_renumbering_and_comparisons_are_broad(self):
        sources = [{"number": i, "text": str(i)} for i in range(1, 11)]
        self.assertEqual([s["number"] for s in limit_context_sources("What is a concept?", sources)], [1, 2, 3, 4, 5])
        self.assertEqual(limit_context_sources("How do alpha and beta differ?", sources), sources)
        self.assertEqual(limit_context_sources("What is alpha? How is beta used?", sources), sources)

    def test_late_passage_can_add_new_query_coverage_without_renumbering(self):
        sources = [{"number": n, "text": "alpha information and context about a substantial detailed technical topic"} for n in range(1, 7)]
        sources[-1]["text"] = "beta information and additional detailed context about the subject and its properties"
        chosen = limit_context_sources("What properties of alpha and beta are important?", sources, limit=5)
        self.assertIn(6, [item["number"] for item in chosen])
        self.assertEqual([item["number"] for item in chosen], sorted(item["number"] for item in chosen))

    def test_ambiguous_top_matches_keep_all_passages(self):
        sources = [{"number": 1, "text": "A quantum field is a field associated with quantum particles and used throughout physics."},
                   {"number": 2, "text": "The quantum field is defined throughout modern physics as a field of quantum particles."}]
        self.assertEqual(focus_sources("What is a quantum field in physics?", sources), sources)


if __name__ == "__main__":
    unittest.main()
