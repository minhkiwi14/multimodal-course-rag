import unittest
from unittest.mock import patch

from guarded_nli_verifier import combine_reviews, retry_guarded, verify_guarded


class GuardedNLITests(unittest.TestCase):
    def setUp(self):
        self.answer = 'The measured running time is linear [1].'
        self.source = {'number': 1, 'text': 'The measured running time is linear.'}
        self.good = {'claims': [{'answer_span': self.answer, 'citations': [1], 'verdict': 'supported',
                                 'source_number': 1, 'evidence_quote': 'The measured running time is linear.',
                                 'validation_errors': []}], 'warnings': []}

    def test_support_requires_valid_complete_citation_review(self):
        nli = {'nli_label': 'entailment', 'verdict': 'supported'}
        self.assertTrue(combine_reviews(self.answer, nli, self.good)['operational_accept'])
        bad = {'claims': [{**self.good['claims'][0], 'validation_errors': ['quote not found']}], 'warnings': []}
        result = combine_reviews(self.answer, nli, bad)
        self.assertEqual(result['verdict'], 'unclear')
        self.assertFalse(result['operational_accept'])
        with self.assertRaises(ValueError): combine_reviews(self.answer, nli)

    def test_neutral_and_contradiction_never_accept_or_call_model(self):
        with patch('guarded_nli_verifier.verify_individual') as reviewer:
            neutral = verify_guarded(self.answer, self.source, {'nli_label': 'neutral'}, 'model')
            contradiction = verify_guarded(self.answer, self.source, {'nli_label': 'contradiction'}, 'model')
        reviewer.assert_not_called()
        self.assertEqual(neutral['verdict'], 'unclear')
        self.assertEqual(contradiction['verdict'], 'unsupported')
        self.assertFalse(neutral['operational_accept'])
        self.assertFalse(contradiction['operational_accept'])

    def test_reviewer_failure_does_not_become_support(self):
        with patch('guarded_nli_verifier.verify_individual', side_effect=TimeoutError('offline')):
            with self.assertRaises(TimeoutError):
                verify_guarded(self.answer, self.source, {'nli_label': 'entailment'}, 'model')

    def test_retry_requires_both_valid_review_and_quote_entailment(self):
        original = {'verdict': 'unclear', 'operational_accept': False, 'nli': {'nli_label': 'entailment'}}
        with patch('guarded_nli_verifier.verify_second_prompt', return_value=self.good):
            blocked = retry_guarded(self.answer, self.source, original, lambda *_: {'nli_label': 'contradiction'}, 'model')
            accepted = retry_guarded(self.answer, self.source, original, lambda *_: {'nli_label': 'entailment'}, 'model')
        self.assertFalse(blocked['operational_accept'])
        self.assertTrue(accepted['operational_accept'])
        self.assertEqual(original['verdict'], 'unclear')

    def test_retry_never_overrides_nli_contradiction(self):
        original = {'verdict': 'unsupported', 'operational_accept': False, 'nli': {'nli_label': 'contradiction'}}
        with patch('guarded_nli_verifier.verify_second_prompt') as reviewer:
            result = retry_guarded(self.answer, self.source, original, None, 'model')
        reviewer.assert_not_called()
        self.assertFalse(result['operational_accept'])

    def test_retry_rejects_a_bare_heading(self):
        original = {'verdict': 'unclear', 'operational_accept': False, 'nli': {'nli_label': 'entailment'}}
        heading = {'claims': [{**self.good['claims'][0], 'evidence_quote': 'congestion control:'}], 'warnings': []}
        with patch('guarded_nli_verifier.verify_second_prompt', return_value=heading):
            result = retry_guarded(self.answer, self.source, original, lambda *_: {'nli_label': 'entailment'}, 'model')
        self.assertFalse(result['operational_accept'])
        self.assertIn('too short', result['retry_reason'])


if __name__ == '__main__':
    unittest.main()
