import unittest
from alignment_guards import explicit_math_definition_coverage, explicit_question_coverage_issues, derivative_limit_coverage

class AlignmentGuardTests(unittest.TestCase):
    def test_eigenvalue_requires_cited_equation_and_nonzero_vector(self):
        q = "What are an eigenvalue and eigenvector?"
        answer = r"An eigenvalue \(\lambda\) has a non-zero eigenvector v satisfying \(Av = \lambda v\) [1]."
        source = [{"number": 1, "text": "An eigenvalue λ has a nonzero eigenvector v if Av = λv."}]
        self.assertTrue(explicit_math_definition_coverage(q, answer, source))
        self.assertIsNone(explicit_math_definition_coverage(q, answer.replace('non-zero', 'zero'), source))
        self.assertIsNone(explicit_math_definition_coverage(q, answer.replace('Av =', 'Av ≠'), source))
        self.assertIsNone(explicit_math_definition_coverage(q, answer.replace('[1]', '[2]'), source))
        self.assertIsNone(explicit_math_definition_coverage(q, 'Not ' + answer, source))

    def test_derivative_guard_requires_full_quotient_existence_and_cited_source(self):
        q = "How is the derivative defined using a limit?"
        source = [{"number": 1, "text": "The derivative f′(x0) = lim h→0 f(x0 + h) − f(x0) h."}]
        answer = r"The derivative is \lim_{h \to 0} \frac{f(x_0+h)-f(x_0)}{h} [1], if it exists."
        self.assertTrue(derivative_limit_coverage(q, answer, source))
        self.assertIsNone(derivative_limit_coverage(q, answer.replace('{h}', '{2h}'), source))
        self.assertIsNone(derivative_limit_coverage(q, answer.replace('if it exists', 'always'), source))
        self.assertIsNone(derivative_limit_coverage(q, answer.replace('[1]', '[2]'), source))
        self.assertIsNone(derivative_limit_coverage(q, answer, [{"number": 1, "text": "Unrelated derivative"}]))

    def test_derivative_tangent_requires_support_from_its_own_citation(self):
        q = "How is the derivative defined using a limit?"
        source = [{"number": 1, "text": "The derivative f′(x0) = lim h→0 f(x0 + h) − f(x0) h."},
                  {"number": 2, "text": "Consider the tangent and gradient of a chord."}]
        answer = r"The derivative is \lim_{h \to 0} \frac{f(x_0+h)-f(x_0)}{h} [1]. If it exists, the tangent slope is the limit [2]."
        self.assertIsNone(derivative_limit_coverage(q, answer, source))
        source[1]["text"] = "The derivative is the slope of the tangent line."
        self.assertTrue(derivative_limit_coverage(q, answer, source))
        self.assertIsNone(derivative_limit_coverage(q, answer.replace('[2]', '[3]'), source))

    def test_first_order_equation_requires_matching_cited_expression(self):
        question = "What is the standard form of a first-order linear differential equation?"
        source = [{"number": 1, "text": "First order linear ODE: y ′ + p(t)y = g(t)."}]
        answer = "The first-order linear ODE is y' + p(t)y = g(t) [1]."
        self.assertTrue(explicit_math_definition_coverage(question, answer, source))
        self.assertIsNone(explicit_math_definition_coverage(question, answer.replace('g(t)', 'f(t)'), source))
        self.assertIsNone(explicit_math_definition_coverage(question, answer.replace('[1]', '[2]'), source))
        self.assertIsNone(explicit_math_definition_coverage(question, 'Not ' + answer, source))

    def test_limit_question_requires_limit_not_just_notation(self):
        question = "How is the derivative defined using a limit?"
        self.assertTrue(explicit_question_coverage_issues(question, "It is denoted f'(x) [1]."))
        self.assertFalse(explicit_question_coverage_issues(question, r"It is \lim_{h \to 0} (f(x+h)-f(x))/h [1]."))
        self.assertFalse(explicit_question_coverage_issues("How is it defined?", "It is denoted f'(x) [1]."))

    def test_formal_bound_accepts_positive_constants_in_prose_and_latex(self):
        q = "What does T(n) = O(f(n)) mean in Big O?"
        source = [{"number": 1, "text": "T(n) = O(f(n)) if constant c > 0 and constant n0 > 0 for all n > n0: T(n) ≤ c f(n)."}]
        answer = r"T(n) = O(f(n)) if there exist positive constants c and n_0 such that T(n) \leq c \cdot f(n) for all n > n_0 [1]."
        self.assertTrue(explicit_math_definition_coverage(q, answer, source))
        self.assertIsNone(explicit_math_definition_coverage(q, answer.replace('positive constants', 'constants'), source))

    def test_formal_bound_rejects_extra_nonnegativity_and_missing_condition(self):
        q = "What does T(n) = O(f(n)) mean in Big O?"
        source = [{"number": 1, "text": "T(n) = O(f(n)) if constant c > 0 and constant n0 > 0 for all n > n0: T(n) ≤ c f(n)."}]
        answer = "T(n) = O(f(n)) if c > 0 and n0 > 0 for all n ≥ n0, T(n) ≤ c*f(n) [1]."
        self.assertTrue(explicit_math_definition_coverage(q, answer, source))
        self.assertIsNone(explicit_math_definition_coverage(q, answer.replace('T(n) ≤', '0 ≤ T(n) ≤'), source))
        self.assertIsNone(explicit_math_definition_coverage(q, answer.replace('n0 > 0', 'n0'), source))
        self.assertIsNone(explicit_math_definition_coverage(q, answer, [{"number": 1, "text": source[0]['text'].replace('n0 > 0', 'n0')}]))

if __name__ == '__main__':
    unittest.main()
