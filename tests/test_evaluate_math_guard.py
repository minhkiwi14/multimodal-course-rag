import unittest

from evaluate_math_guard import outcome, summarize


class MathGuardEvaluationTests(unittest.TestCase):
    def test_unrecognized_is_not_a_verified_pass(self):
        inspection = {'issues': [], 'ambiguous': 0, 'status': 'unrecognized'}
        self.assertEqual(outcome(inspection), 'unrecognized')
        cases = [{'expected': 'no_flag', 'candidate': {'outcome': 'unrecognized'}},
                 {'expected': 'unrecognized', 'candidate': {'outcome': 'flag'}}]
        summary = summarize(cases, 'candidate')
        self.assertEqual(summary['compatible_checked_without_flag'], 0)
        self.assertEqual(summary['compatible_not_checked'], 1)
        self.assertEqual(summary['flags_on_unresolved_cases'], 1)


if __name__ == '__main__': unittest.main()
