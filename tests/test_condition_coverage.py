import unittest

from condition_coverage import conjoined_conditions_explicitly_answered


class ConditionCoverageTests(unittest.TestCase):
    def setUp(self):
        self.sources = [{"text": "When does it apply?\n( Valid[index] = TRUE ) AND\n( Tag[index] = Tag[address] )"}]
        self.question = "What conditions must hold?"

    def test_both_affirmative_conditions_are_required(self):
        self.assertTrue(conjoined_conditions_explicitly_answered(self.question, self.sources, "The valid bit is TRUE and the tag matches the address."))
        self.assertFalse(conjoined_conditions_explicitly_answered(self.question, self.sources, "The valid bit is TRUE."))
        self.assertFalse(conjoined_conditions_explicitly_answered(self.question, self.sources, "The valid bit is TRUE but the tag does not match."))
        self.assertFalse(conjoined_conditions_explicitly_answered(self.question, self.sources, "The valid bit is TRUE and the tag matches unrelated data."))

    def test_does_not_guess_for_other_questions_or_multiple_sources(self):
        answer = "The valid bit is TRUE and the tag matches."
        self.assertFalse(conjoined_conditions_explicitly_answered("Explain the topic", self.sources, answer))
        self.assertFalse(conjoined_conditions_explicitly_answered(self.question, self.sources * 2, answer))


if __name__ == "__main__":
    unittest.main()
