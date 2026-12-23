import unittest
from fractions import Fraction

from safe_math_expressions import expressions_equivalent, extract_comparisons, parse_expression


class SafeMathExpressionTests(unittest.TestCase):
    def test_exact_arithmetic_and_nested_calls(self):
        self.assertEqual(parse_expression('3+1'), ('number', Fraction(4)))
        self.assertEqual(parse_expression('1/2'), ('number', Fraction(1, 2)))
        self.assertEqual(parse_expression('f(g(x))'), ('call', 'f', ('call', 'g', ('name', 'x'))))

    def test_unsupported_input_and_resources_are_not_evaluated(self):
        for text in ["__import__('os').system('echo unsafe')", 'x.__class__', '1/0', '2**100', '1e999999', '[x for x in y]', 'O(f(n))']:
            with self.subTest(text=text): self.assertIsNone(parse_expression(text))

    def test_does_not_parse_only_part_of_invalid_operand(self):
        self.assertEqual(extract_comparisons('x ≤ 1/0'), [])
        self.assertEqual(extract_comparisons('T(n) ≤ c f(n)'), [])
        self.assertEqual(extract_comparisons('T(n) = O(f(n))'), [])
        result = extract_comparisons('The bound is x+y ≤ 3+1')
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0]['right'], ('number', Fraction(4)))

    def test_bounded_equivalence_preserves_symbolic_factor_order_and_domains(self):
        def eq(a, b): return expressions_equivalent(parse_expression(a), parse_expression(b))
        self.assertTrue(eq('x+y', 'y+x'))
        self.assertTrue(eq('x*(y+1)', 'x*y+x'))
        self.assertTrue(eq('f(x+y)', 'f(y+x)'))
        self.assertFalse(eq('x*y', 'y*x'))
        self.assertFalse(eq('x/x', '1'))
        self.assertFalse(eq('x/(x-x)', '1'))

    def test_numeric_implicit_multiplication_and_domain_constraints(self):
        self.assertTrue(expressions_equivalent(parse_expression('2(x+1)'), parse_expression('2*x+2')))
        self.assertTrue(expressions_equivalent(parse_expression('(x+1)(x-1)'), parse_expression('x*x-1')))
        self.assertIsNone(parse_expression('f(x)(x+1)'))
        self.assertEqual(extract_comparisons('f(x)(x+1) ≤ 4'), [])
        division, one = parse_expression('x/x'), parse_expression('1')
        self.assertFalse(expressions_equivalent(division, one))
        self.assertTrue(expressions_equivalent(division, one, {'x'}))
        self.assertFalse(expressions_equivalent(parse_expression('y/y'), one, {'x'}))

    def test_rational_cancellation_requires_exact_shared_exclusion(self):
        quotient = parse_expression('(x*x-1)/(x-1)')
        reduced = parse_expression('x+1')
        self.assertFalse(expressions_equivalent(quotient, reduced))
        self.assertTrue(expressions_equivalent(quotient, reduced, scalar_exclusions={('x', Fraction(1))}))
        self.assertFalse(expressions_equivalent(quotient, reduced, scalar_exclusions={('x', Fraction(0))}))
        self.assertFalse(expressions_equivalent(parse_expression('(x*x-2)/(x-1)'), reduced,
                                                scalar_exclusions={('x', Fraction(1))}))
        self.assertFalse(expressions_equivalent(parse_expression('(x*y-1)/(x-1)'), reduced,
                                                scalar_exclusions={('x', Fraction(1))}))


if __name__ == '__main__': unittest.main()
