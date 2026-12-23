"""Regression tests for scoped, real-scalar rational comparisons."""
import unittest
from symbolic_claim_guards import inspect_symbolic_claim

class ScopedRationalChecks(unittest.TestCase):
    def outcome(self, claim, passage):
        result = inspect_symbolic_claim(claim, passage)
        return 'flag' if result['issues'] else 'ambiguous' if result['ambiguous'] else result['status']

    def test_multivariate_cancellation_and_reversal(self):
        scope = 'for real scalars x,y with x-y!=0, '
        source = scope + 'x+y <= 3'
        self.assertEqual(self.outcome(scope + '(x*x-y*y)/(x-y) <= 3', source), 'checked')
        self.assertEqual(self.outcome(scope + '(x*x-y*y)/(x-y) > 3', source), 'flag')

    def test_nonlinear_denominator_requires_strict_condition(self):
        expression = '(x*x+1)*x/(x*x+1) <= 3'
        source = 'x <= 3'
        scope = 'for real scalar x with x*x+1>0, '
        self.assertEqual(self.outcome(scope + expression, scope + source), 'checked')
        scope = 'for real scalar x with x*x+1>=0, '
        self.assertEqual(self.outcome(scope + expression, scope + source), 'checked')
        scope = 'for real scalar x with x*x>=0, '
        self.assertEqual(self.outcome(scope + 'x*x/x <= 3', scope + source), 'ambiguous')

    def test_mismatched_domains_and_undefined_expressions(self):
        claim = 'for real scalars x,y with x!=0 and y!=0, (x+y)/(x*y) <= 3'
        self.assertEqual(self.outcome(claim, 'for real scalars x,y with x!=0, 1/x+1/y <= 3'), 'unmatched')
        scope = 'for real scalar x with x>=0, '
        self.assertEqual(self.outcome(scope + 'x*x/x <= 3', scope + 'x <= 3'), 'ambiguous')
        scope = 'for real scalar x with x>0 and x<=0, '
        self.assertEqual(self.outcome(scope + 'x*x/x <= 3', scope + 'x <= 3'), 'ambiguous')

    def test_equivalent_conditions_and_inferred_positivity(self):
        claim = 'for real scalars x,y with x>0, (x*x+1)*y/(x*x+1) <= 3'
        source = 'for real scalars x,y with x>=0 and x!=0, y <= 3'
        self.assertEqual(self.outcome(claim, source), 'checked')
        self.assertEqual(self.outcome(claim, source.replace('x>=0 and x!=0', 'x>=0')), 'unmatched')
        claim = 'for real scalars x,y with x!=0 and y>=0, (x*x+y*y)*x/(x*x+y*y) <= 3'
        source = 'for real scalars x,y with x!=0 and y>=0, x <= 3'
        self.assertEqual(self.outcome(claim, source), 'checked')
        self.assertEqual(self.outcome(claim.replace('x!=0', 'x>=0'), source.replace('x!=0', 'x>=0')), 'ambiguous')

    def test_intervals_quadratics_and_boundaries(self):
        claim = 'for real scalar x with x>2 and x>0, (x-1)*x/(x-1) <= 3'
        source = 'for real scalar x with x>2, x <= 3'
        self.assertEqual(self.outcome(claim, source), 'checked')
        self.assertEqual(self.outcome(claim, source.replace('x>2', 'x>=2')), 'unmatched')
        claim = 'for real scalar x with x>=1, (x-1)*x/(x-1) <= 3'
        source = 'for real scalar x with x>=1, x <= 3'
        self.assertEqual(self.outcome(claim, source), 'ambiguous')
        scope = 'for real scalar x with x>=0, '
        self.assertEqual(self.outcome(scope + '(x*x-2*x+2)*x/(x*x-2*x+2) <= 3', scope + 'x <= 3'), 'checked')
        self.assertEqual(self.outcome(scope + '(x*x-2*x+1)*x/(x*x-2*x+1) <= 3', scope + 'x <= 3'), 'ambiguous')
        scope = 'for real scalar x with x>2 and x<1, '
        self.assertEqual(self.outcome(scope + '(x-1)*x/(x-1) <= 3', scope + 'x <= 3'), 'ambiguous')

    def test_relational_domains_and_quadratic_forms(self):
        claim = 'for real scalars x,y,z with x>y and y>=z and x>z, (x-z)*x/(x-z) <= 3'
        source = 'for real scalars x,y,z with x>y and y>=z, x <= 3'
        self.assertEqual(self.outcome(claim, source), 'checked')
        self.assertEqual(self.outcome(claim.replace('x>y', 'x>=y').replace('x>z', 'x>=z'), source.replace('x>y', 'x>=y')), 'ambiguous')
        contradictory = 'for real scalars x,y with x>y and y>=x, '
        self.assertEqual(self.outcome(contradictory + '(x-y)*x/(x-y) <= 3', contradictory + 'x <= 3'), 'ambiguous')
        contradictory = 'for real scalars x,y with x>=y and y>=x and x!=y, '
        self.assertEqual(self.outcome(contradictory + '(x*x+1)*x/(x*x+1) <= 3', contradictory + 'x <= 3'), 'ambiguous')
        scope = 'for real scalars x,y with x>=0, '
        self.assertEqual(self.outcome(scope + '(x*x+x*y+y*y+1)*x/(x*x+x*y+y*y+1) <= 3', scope + 'x <= 3'), 'checked')
        self.assertEqual(self.outcome(scope + '(x*x+2*x*y+y*y)*x/(x*x+2*x*y+y*y) <= 3', scope + 'x <= 3'), 'ambiguous')
        self.assertEqual(self.outcome(scope + '(x*x+3*x*y+y*y+1)*x/(x*x+3*x*y+y*y+1) <= 3', scope + 'x <= 3'), 'ambiguous')

    def test_general_linear_and_shifted_quadratic(self):
        claim = 'for real scalars x,y with x+y>2 and y<=1 and x>1, (x-1)*x/(x-1) <= 3'
        source = 'for real scalars x,y with x+y>2 and y<=1, x <= 3'
        self.assertEqual(self.outcome(claim, source), 'checked')
        scope = 'for real scalars x,y with x+y>=2 and y<=1, '
        self.assertEqual(self.outcome(scope + '(x-1)*x/(x-1) <= 3', scope + 'x <= 3'), 'ambiguous')
        scope = 'for real scalars x,y with x+y>=2 and x+y<=2 and x+y!=2, '
        self.assertEqual(self.outcome(scope + '(x*x+1)*x/(x*x+1) <= 3', scope + 'x <= 3'), 'ambiguous')
        scope = 'for real scalars x,y with x>=0, '
        q = 'x*x+x*y+y*y-2*x+2'
        self.assertEqual(self.outcome(scope + f'({q})*x/({q}) <= 3', scope + 'x <= 3'), 'checked')
        q = 'x*x+2*x*y+y*y-2*x+1'
        self.assertEqual(self.outcome(scope + f'({q})*x/({q}) <= 3', scope + 'x <= 3'), 'ambiguous')

    def test_three_variable_quadratics_and_implied_disequality(self):
        claim = 'for real scalars x,y with x+y>2 and y<=1 and x!=1, (x-1)*x/(x-1) <= 3'
        source = 'for real scalars x,y with x+y>2 and y<=1, x <= 3'
        self.assertEqual(self.outcome(claim, source), 'checked')
        claim = claim.replace('x+y>2', 'x+y>=2')
        source = source.replace('x+y>2', 'x+y>=2')
        self.assertEqual(self.outcome(claim, source), 'unmatched')
        scope = 'for real scalars x,y,z with x>=0, '
        q = 'x*x+x*y+y*y+z*z-2*x+2'
        self.assertEqual(self.outcome(scope + f'({q})/({q}) <= 3', scope + '1 <= 3'), 'checked')
        q = 'x*x+x*y+y*y+z*z-2*x+4/3'
        self.assertEqual(self.outcome(scope + f'({q})/({q}) <= 3', scope + '1 <= 3'), 'ambiguous')
        q = 'x*x+3*x*y+y*y+z*z+1'
        self.assertEqual(self.outcome(scope + f'({q})/({q}) <= 3', scope + '1 <= 3'), 'ambiguous')

    def test_no_partial_statement_or_unsupported_call(self):
        scope = 'for real scalars x,y with x!=0 and y!=0, '
        self.assertEqual(self.outcome(scope + 'x/y <= 3 and x>1', scope + 'x/y <= 3'), 'unmatched')
        self.assertEqual(self.outcome(scope + 'sin(x)/y <= 3', scope + 'sin(x)/y <= 3'), 'ambiguous')

if __name__ == '__main__': unittest.main()
