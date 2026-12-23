import unittest

from evaluate_stronger_claim_verifier import compare_gate


class StrongerClaimVerifierTests(unittest.TestCase):
    def test_models_share_review_but_keep_independent_nli_decisions(self):
        answer = 'The measured running time is linear [1].'
        review = {'claims': [{'answer_span': answer, 'citations': [1], 'verdict': 'supported',
                              'source_number': 1, 'validation_errors': []}], 'warnings': []}
        small = {'nli_label': 'contradiction'}; large = {'nli_label': 'entailment'}
        result = compare_gate(answer, small, large, review)
        self.assertEqual(result['small_gate']['verdict'], 'unsupported')
        self.assertTrue(result['larger_gate']['operational_accept'])

    def test_missing_shared_review_never_accepts_entailment(self):
        with self.assertRaises(ValueError):
            compare_gate('Claim [1].', {'nli_label': 'neutral'}, {'nli_label': 'entailment'}, None)


if __name__ == '__main__':
    unittest.main()
