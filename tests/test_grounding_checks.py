import unittest

from grounding_checks import missing_conjoined_conditions, safe_answer, unsupported_quotes


class GroundingChecksTests(unittest.TestCase):
    def test_fabricated_quote_triggers_scoped_abstention(self):
        question = "How does the cache work?"
        sources = [{"text": "This page is a table of contents."}]
        answer = 'The page says "This is an invented cache explanation." [1]'
        result, quotes = safe_answer(question, sources, answer)
        self.assertEqual(quotes, ["This is an invented cache explanation."])
        self.assertIn("could not verify", result)

    def test_question_and_source_quotes_are_allowed_with_whitespace_differences(self):
        question = 'What is meant by "this long quoted example question"?'
        sources = [{"text": "This is a supported\nquotation in the source."}]
        answer = 'For "this long quoted example question", [1] says “This is a supported quotation in the source.”'
        self.assertEqual(unsupported_quotes(question, sources, answer), [])
        self.assertEqual(safe_answer(question, sources, answer)[0], answer)

    def test_attributed_quote_must_match_the_cited_source_even_across_newlines(self):
        sources = [{"number": 4, "text": "First order equations"},
                   {"number": 5, "text": "This exact long quotation belongs to another source."}]
        answer = 'The passage [4] states:\n\n"This exact long quotation belongs to another source."'
        self.assertTrue(unsupported_quotes("Question?", sources, answer))
        self.assertFalse(unsupported_quotes("Question?", sources, answer.replace("[4]", "[5]")))

    def test_explicit_conjoined_conditions_require_both_names(self):
        source = [{"text": "( Valid[index] = TRUE ) AND\n( Tag[index] = Tag[address] )"}]
        self.assertEqual(missing_conjoined_conditions("What conditions must hold?", source, "The valid bit must be true."), ["Tag"])
        self.assertEqual(missing_conjoined_conditions("What conditions must hold?", source, "The valid bit is true and the tag matches."), [])
        self.assertEqual(missing_conjoined_conditions("What is this?", source, "The valid bit must be true."), [])


if __name__ == "__main__":
    unittest.main()
