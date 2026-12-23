import unittest
from evaluate_claim_pairs import summarize
from claim_verifier_consensus import consensus_reviews
from citation_verifier import review_issues

class ClaimEvaluationTests(unittest.TestCase):
    def test_consensus_requires_two_complete_valid_reviews(self):
        answer = 'The result is linear [1].'
        def review(verdict, errors=None):
            return {'claims': [{'answer_span': answer, 'citations': [1], 'verdict': verdict,
                                'source_number': 1 if verdict == 'supported' else 0,
                                'evidence_quote': 'The result is linear.' if verdict == 'supported' else '',
                                'validation_errors': errors or []}], 'warnings': []}
        accepted = consensus_reviews(answer, review('supported'), review('supported'))
        self.assertEqual(accepted['claims'][0]['verdict'], 'supported')
        disagreement = consensus_reviews(answer, review('supported'), review('unsupported'))
        self.assertEqual(disagreement['claims'][0]['verdict'], 'unclear')
        invalid = consensus_reviews(answer, review('supported'), review('supported', ['quote not found']))
        self.assertEqual(invalid['claims'][0]['verdict'], 'unclear')
        self.assertTrue(review_issues(answer, invalid))
    def test_separates_abstentions_from_binary_accuracy_and_acceptance(self):
        records = [
            {'gold':'supported','verdict':'supported','operational_accept':True},
            {'gold':'unsupported','verdict':'supported','operational_accept':False},
            {'gold':'unsupported','verdict':'unclear','operational_accept':False},
            {'gold':'supported','verdict':'error','operational_accept':False},
        ]
        result=summarize(records)
        self.assertEqual(result['classified_accuracy'],0.5)
        self.assertEqual(result['accuracy_counting_abstentions_and_errors_as_not_correct'],0.25)
        self.assertEqual(result['unsupported_false_support_rate'],0.5)
        self.assertEqual(result['unsupported_operational_accept_rate'],0)
        self.assertEqual(result['counts']['supported_not_accepted'],1)

if __name__=='__main__':unittest.main()
