import unittest
from unittest.mock import patch

from focused_citation_review import focused_retry


class FocusedCitationReviewTests(unittest.TestCase):
    def setUp(self):
        self.answer = 'The result grows linearly with input size [1].'
        self.text = 'The result grows linearly with input size, which the lecture explains using the measured running time.'
        self.source = {'number': 1, 'text': self.text}
        self.original = {'verdict': 'unclear', 'operational_accept': False}
        self.review = {'claims': [{'answer_span': self.answer, 'citations': [1], 'verdict': 'supported',
                                   'source_number': 1, 'evidence_quote': self.text, 'validation_errors': []}], 'warnings': []}

    def test_acceptance_requires_focused_nli_and_valid_review(self):
        with patch('focused_citation_review.fallback_evidence_window', return_value=self.text), \
             patch('focused_citation_review.verify_second_prompt', return_value=self.review):
            approved = focused_retry(self.answer, self.source, {'nli_label': 'entailment'}, self.original,
                                     lambda *_: {'nli_label': 'entailment'}, 'model')
            rejected = focused_retry(self.answer, self.source, {'nli_label': 'entailment'}, self.original,
                                     lambda *_: {'nli_label': 'contradiction'}, 'model')
        self.assertTrue(approved['operational_accept'])
        self.assertEqual(approved['supporting_evidence'], self.text)
        self.assertFalse(rejected['operational_accept'])
        self.assertFalse(self.original['operational_accept'])

    def test_unrelated_window_and_invalid_review_never_accept(self):
        with patch('focused_citation_review.fallback_evidence_window', return_value='Unrelated invented evidence is provided here.'):
            result = focused_retry(self.answer, self.source, {'nli_label': 'entailment'}, self.original, None, 'model')
        self.assertFalse(result['operational_accept'])
        invalid = {'claims': [{**self.review['claims'][0], 'validation_errors': ['quote not found']}], 'warnings': []}
        with patch('focused_citation_review.fallback_evidence_window', return_value=self.text), \
             patch('focused_citation_review.verify_second_prompt', return_value=invalid):
            result = focused_retry(self.answer, self.source, {'nli_label': 'entailment'}, self.original,
                                   lambda *_: {'nli_label': 'entailment'}, 'model')
        self.assertFalse(result['operational_accept'])

    def test_full_nli_nonentailment_is_not_overridden(self):
        with patch('focused_citation_review.verify_second_prompt') as reviewer:
            result = focused_retry(self.answer, self.source, {'nli_label': 'contradiction'}, self.original, None, 'model')
        reviewer.assert_not_called()
        self.assertFalse(result['operational_accept'])

    def test_window_entailment_does_not_rescue_irrelevant_selected_line(self):
        predictions = iter([{'nli_label': 'entailment'}, {'nli_label': 'neutral'}])
        with patch('focused_citation_review.fallback_evidence_window', return_value=self.text), \
             patch('focused_citation_review.verify_second_prompt', return_value=self.review):
            result = focused_retry(self.answer, self.source, {'nli_label': 'entailment'}, self.original,
                                   lambda *_: next(predictions), 'model')
        self.assertFalse(result['operational_accept'])
        self.assertEqual(result['focused_reason'], 'The selected citation line did not entail the claim')

    def test_selected_unrelated_line_is_rejected_even_if_nli_agrees(self):
        unrelated = 'This historical development became widely used before the year 2002.'
        window = unrelated + '\n' + self.text
        source = {'number': 1, 'text': window}
        review = {'claims': [{**self.review['claims'][0], 'evidence_quote': unrelated}], 'warnings': []}
        with patch('focused_citation_review.fallback_evidence_window', return_value=window), \
             patch('focused_citation_review.verify_second_prompt', return_value=review):
            result = focused_retry(self.answer, source, {'nli_label': 'entailment'}, self.original,
                                   lambda *_: {'nli_label': 'entailment'}, 'model')
        self.assertFalse(result['operational_accept'])
        self.assertIn('insufficient content overlap', result['focused_reason'])


if __name__ == '__main__': unittest.main()
