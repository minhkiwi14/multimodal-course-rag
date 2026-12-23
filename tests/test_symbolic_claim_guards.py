import unittest

from symbolic_claim_guards import guard_selected_span, inspect_symbolic_claim, symbolic_support_issues


class SymbolicClaimGuardTests(unittest.TestCase):
    def test_opposite_bound_direction_is_not_established(self):
        claim = 'T(n) is at least c times f(n) for large n.'
        issues = symbolic_support_issues(claim, 'T(n) ≤ c f (n)')
        self.assertEqual([x['kind'] for x in issues], ['bound_direction_not_established'])
        self.assertEqual(symbolic_support_issues('T(n) is at most c times f(n).', 'T(n) ≤ c f(n)'), [])

    def test_prose_before_function_is_not_a_coefficient(self):
        claim = 'The formal definition requires T(n) to be at least c times f(n) for all n greater than n0.'
        issues = symbolic_support_issues(claim, 'T(n) ≤ c f (n)')
        self.assertEqual([item['kind'] for item in issues], ['bound_direction_not_established'])

    def test_bounds_must_compare_same_expressions(self):
        self.assertEqual(symbolic_support_issues('T(n) is at least c times f(n).', 'S(n) ≤ c f(n)'), [])
        self.assertEqual(symbolic_support_issues('T(n) is at least c times f(n).', 'T(n) ≤ d f(n)'), [])
        self.assertEqual(symbolic_support_issues('T(n) is at least c times f(n).', 'T(n) ≤ c f(n) and T(n) ≥ c f(n)'), [])

    def test_limit_targets_and_variable_scoping(self):
        claim = 'The limit as h approaches infinity is the derivative.'
        self.assertEqual(symbolic_support_issues(claim, 'The limit uses h→0.')[0]['kind'], 'limit_target_not_established')
        self.assertEqual(symbolic_support_issues('As h approaches zero, the limit exists.', 'lim h→0.0'), [])
        self.assertEqual(symbolic_support_issues('As h approaches zero, the limit exists.', 'lim h→-0'), [])
        self.assertEqual(symbolic_support_issues(claim, 'lim x→0.'), [])
        self.assertEqual(symbolic_support_issues(claim, 'lim h→0 and lim h→∞.'), [])

    def test_flags_withhold_and_clear_accepted_evidence(self):
        original = {'verdict': 'supported', 'operational_accept': True,
                    'selected_span': {'text': 'T(n) ≤ c f(n)'},
                    'supporting_evidence': 'T(n) ≤ c f(n)', 'supporting_source_number': 1}
        result = guard_selected_span('T(n) is at least c times f(n).', original)
        self.assertEqual(result['verdict'], 'unclear')
        self.assertFalse(result['operational_accept'])
        self.assertNotIn('supporting_evidence', result)
        self.assertTrue(original['operational_accept'])

    def test_unmatched_notation_is_not_claimed_as_verified(self):
        self.assertEqual(symbolic_support_issues('The function grows quickly.', 'A short unrelated passage.'), [])
        decision = {'verdict': 'unclear', 'operational_accept': False}
        self.assertEqual(guard_selected_span('A claim', decision), decision)

    def test_original_gate_acceptance_is_checked_against_cited_source(self):
        original = {'verdict': 'supported', 'operational_accept': True}
        result = guard_selected_span('The limit as h approaches infinity.', original, 'The definition uses lim h→0.')
        self.assertEqual(result['symbolic_guard_scope'], 'full_cited_source')
        self.assertEqual(result['verdict'], 'unclear')
        self.assertFalse(result['operational_accept'])

    def test_missing_source_scope_is_reported(self):
        result = guard_selected_span('A claim', {'verdict': 'supported', 'operational_accept': True})
        self.assertEqual(result['symbolic_guard_scope'], 'not checked: no selected span or source text')

    def test_latex_and_reversed_inequalities(self):
        passage = r'T(n) \leq c \cdot f(n)'
        self.assertTrue(symbolic_support_issues(r'T(n) \geq c*f(n)', passage))
        self.assertFalse(symbolic_support_issues('c f(n) ≥ T(n)', passage))
        self.assertTrue(symbolic_support_issues('c f(n) ≤ T(n)', passage))

    def test_strictness_and_numeric_bounds(self):
        self.assertTrue(symbolic_support_issues('x < 3', 'x ≤ 3'))
        self.assertFalse(symbolic_support_issues('x ≤ 3', 'x < 3'))
        self.assertTrue(symbolic_support_issues('x = 3', 'x ≤ 3'))
        self.assertFalse(symbolic_support_issues('3 ≥ x', 'x ≤ 3'))

    def test_one_sided_and_signed_limits(self):
        self.assertFalse(symbolic_support_issues('x approaches 0^+', r'\lim_{x\to 0}'))
        self.assertTrue(symbolic_support_issues('x approaches zero', r'\lim_{x\to 0^{+}}'))
        self.assertTrue(symbolic_support_issues(r'\lim_{x\to-\infty}', r'\lim_{x\to\infty}'))
        self.assertTrue(symbolic_support_issues('x→0', 'x→0+'))

    def test_fractional_limit_is_compared_exactly(self):
        result = inspect_symbolic_claim('x→1/2', 'x→0')
        self.assertEqual(result['status'], 'checked')
        self.assertTrue(result['issues'])
        self.assertFalse(symbolic_support_issues(r'\lim_{x\to\frac{1}{2}}', 'x→0.5'))
        self.assertEqual(inspect_symbolic_claim('x→1/0', 'x→0')['status'], 'partial')
        self.assertFalse(symbolic_support_issues('x→1/2^+', 'x→0.5'))
        self.assertTrue(symbolic_support_issues('x→0.5', 'x→1/2^+'))

    def test_compound_arithmetic_and_nested_expressions(self):
        self.assertEqual(inspect_symbolic_claim('x ≤ 3+1', 'x ≤ 4')['status'], 'checked')
        self.assertTrue(symbolic_support_issues('x+y ≥ 3', 'x+y ≤ 3'))
        self.assertFalse(symbolic_support_issues('f(g(x)) ≤ h(x)', 'f(g(x)) ≤ h(x)'))
        self.assertEqual(inspect_symbolic_claim('(x-y) ≥ 0', 'x ≤ 4')['status'], 'unmatched')
        self.assertEqual(inspect_symbolic_claim('T(n) = O(f(n))', 'x ≤ 4')['status'], 'unrecognized')

    def test_partially_parsed_multi_part_claim_is_marked_partial(self):
        result = inspect_symbolic_claim('x≤2 and x+y≥3', 'x≤2 and x+y≤3')
        self.assertEqual(result['status'], 'partial')
        self.assertGreater(result['unparsed_comparisons'], 0)

    def test_compound_latex_targets_and_bounded_equivalence(self):
        self.assertTrue(symbolic_support_issues(r'\lim_{h\to\frac{1+1}{4}}', 'h→0'))
        self.assertFalse(symbolic_support_issues(r'\lim_{x\to\frac{1}{\frac{2}{3}}}', 'x→1.5'))
        self.assertEqual(inspect_symbolic_claim(r'x→\frac{1}{0}', 'x→0')['status'], 'unrecognized')
        self.assertTrue(symbolic_support_issues(r'\frac{x+1}{2}≥3', '0.5*x+0.5 ≤ 3'))
        self.assertEqual(inspect_symbolic_claim('x*y≥2', 'y*x≤2')['status'], 'unmatched')
        self.assertEqual(inspect_symbolic_claim('x/x = 1', '1 = 1')['status'], 'unmatched')

    def test_symbolic_limit_targets_distinguish_equality_and_uncertainty(self):
        self.assertEqual(inspect_symbolic_claim('x→a+1', 'x→1+a')['status'], 'checked')
        self.assertTrue(symbolic_support_issues('x→a+1', 'x→a'))
        self.assertEqual(inspect_symbolic_claim('x→a', 'x→b')['status'], 'partial')
        self.assertEqual(inspect_symbolic_claim('x→1/a', 'x→1/a')['status'], 'partial')
        both = 'for nonzero scalar a, x→1/a'
        self.assertEqual(inspect_symbolic_claim(both, both)['status'], 'checked')

    def test_domain_dependent_identity_requires_shared_local_condition(self):
        claim = 'for nonzero scalar x, x/x ≤ 1'
        passage = 'for nonzero scalar x, 1 ≤ 1'
        result = inspect_symbolic_claim(claim, passage)
        self.assertEqual(result['status'], 'checked')
        self.assertEqual(result['shared_nonzero_scalar_assumptions'], ['x'])
        self.assertEqual(inspect_symbolic_claim('x/x ≤ 1', passage)['status'], 'unmatched')
        self.assertEqual(inspect_symbolic_claim(claim, '1 ≤ 1')['status'], 'unmatched')
        self.assertTrue(symbolic_support_issues('for nonzero scalar x, x/x > 1', passage))
        self.assertEqual(inspect_symbolic_claim('not for nonzero scalar x, x/x ≤ 1', passage)['status'], 'unmatched')
        self.assertEqual(inspect_symbolic_claim(claim, 'for nonzero scalar x, x=0 and 1 ≤ 1')['status'], 'unmatched')
        self.assertEqual(inspect_symbolic_claim(claim, 'for nonzero scalar x, x=0.1 and 1 ≤ 1')['status'], 'checked')

    def test_rational_identity_requires_matching_real_scalar_exclusion(self):
        claim = 'for real scalar x with x≠1, (x*x-1)/(x-1) ≤ 3'
        passage = 'for real scalar x with x≠1, x+1 ≤ 3'
        checked = inspect_symbolic_claim(claim, passage)
        self.assertEqual(checked['status'], 'checked')
        self.assertEqual(checked['shared_real_scalar_exclusions'], [{'variable': 'x', 'excluded': '1'}])
        self.assertTrue(symbolic_support_issues(claim.replace('≤', '≥'), passage))
        self.assertEqual(inspect_symbolic_claim(claim, 'x+1 ≤ 3')['status'], 'unmatched')
        wrong = 'for real scalar x with x≠2, (x*x-1)/(x-1) ≤ 3'
        self.assertEqual(inspect_symbolic_claim(wrong, passage)['status'], 'unmatched')
        self.assertEqual(inspect_symbolic_claim(claim, 'not for real scalar x with x≠1, x+1 ≤ 3')['status'], 'unmatched')
        self.assertEqual(inspect_symbolic_claim(claim, 'for real scalar x with x≠1, x=1 and x+1 ≤ 3')['status'], 'unmatched')

    def test_rational_symbolic_target_requires_both_domain_conditions(self):
        a = 'for real scalar a with a≠1, x→(a*a-1)/(a-1)'
        b = 'for real scalar a with a≠1, x→a+1'
        self.assertEqual(inspect_symbolic_claim(a, b)['status'], 'checked')
        self.assertEqual(inspect_symbolic_claim(a, 'x→a+1')['status'], 'partial')
        self.assertTrue(symbolic_support_issues(a, 'for real scalar a with a≠1, x→a+2'))

    def test_rational_exclusions_handle_fractions_but_not_disjunctions(self):
        a = 'for real scalar x with x≠1/2, ((2*x-1)*(x+2))/(2*x-1) ≤ 3'
        b = 'for real scalar x with x≠0.5, x+2 ≤ 3'
        self.assertEqual(inspect_symbolic_claim(a, b)['status'], 'checked')
        a = 'for real scalar x with x≠1, (x*x-1)/(x-1) ≤ 3'
        self.assertEqual(inspect_symbolic_claim(a, 'for real scalar x with x≠1 or x=1, x+1 ≤ 3')['status'], 'unmatched')
        self.assertEqual(inspect_symbolic_claim(a, 'for real scalar x with x≠1\nx+1 ≤ 3')['status'], 'unmatched')

    def test_natural_language_bound_in_source(self):
        self.assertTrue(symbolic_support_issues('Q(t) is no less than a times R(t)',
                                                'Q(t) is at most a times R(t)'))

    def test_identifiers_and_multiplication_are_not_conflated(self):
        a = inspect_symbolic_claim('cf(n) ≥ T(n)', 'T(n) ≤ c f(n)')
        b = inspect_symbolic_claim('t(n) ≥ c f(n)', 'T(n) ≤ c f(n)')
        self.assertEqual(a['status'], 'unmatched')
        self.assertEqual(b['status'], 'unmatched')

    def test_unrecognized_is_explicit_and_not_approval(self):
        result = inspect_symbolic_claim('The derivative exists.', 'f is continuous.')
        self.assertEqual(result['status'], 'unrecognized')
        self.assertEqual(result['issues'], [])


if __name__ == '__main__': unittest.main()
