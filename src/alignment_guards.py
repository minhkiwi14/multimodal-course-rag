"""Narrow source-backed coverage checks for explicit mathematical definitions."""
import re
import unicodedata
from citation_utils import citation_numbers


def compact_math(text):
    text = unicodedata.normalize('NFKC', text).replace('\\lambda', 'λ').replace('\\leq', '≤').replace('\\geq', '≥').replace('\\cdot', '*')
    text = re.sub(r'\\[()\[\]]', '', text).replace('_', '')
    return re.sub(r'\s+', '', text).casefold()


def tangent_citation_issues(question, answer, sources):
    """Require the cited passage to explicitly connect the tangent and its slope."""
    if 'derivative' not in question.casefold() or not re.search(r"\btangent\b", answer, re.I):
        return []
    claims = re.findall(r"[^.!?]*\btangent\b[^.!?]*(?:[.!?]|$)", answer, re.I)
    for claim in claims:
        cited = citation_numbers(claim)
        if not any(source['number'] in cited and re.search(r"\bslope\b", source.get('text', ''), re.I)
                   and re.search(r"\btangent\b", source.get('text', ''), re.I) for source in sources):
            return ["The tangent-slope claim lacks an explicit supporting cited passage."]
    return []


def derivative_limit_coverage(question, answer, sources):
    """Match a specific difference quotient against cited text without accepting variants."""
    if not re.search(r"\bderivative\b", question, re.I) or not re.search(r"\blimit\b", question, re.I):
        return None
    if re.search(r"\b(?:not|never|cannot|neither)\b", answer, re.I):
        return None
    if not re.search(r"\b(?:if|when|provided)\b[^.]{0,40}\bexists?\b", answer, re.I):
        return None
    normalized = compact_math(answer).replace('−', '-').replace('\\to', '→')
    pattern = r"(?:\\lim|lim)\{?h→0\}?\\frac\{f\(x0\+h\)-f\(x0\)\}\{h\}"
    if not re.search(pattern, normalized):
        return None
    cited = citation_numbers(answer)
    if tangent_citation_issues(question, answer, sources):
        return None
    for source in sources:
        if source['number'] not in cited:
            continue
        text = compact_math(source.get('text', '')).replace('−', '-')
        if 'limh→0f(x0+h)-f(x0)h' in text and 'derivative' in text:
            return 'The cited source and draft both contain the derivative difference quotient.'
    return None


def explicit_math_definition_coverage(question, answer, sources):
    """Return a warning reason only when a narrow cited-source definition pattern is complete."""
    derivative = derivative_limit_coverage(question, answer, sources)
    if derivative:
        return derivative
    cited = citation_numbers(answer)
    passages = [source.get('text', '') for source in sources if source['number'] in cited]
    if len(passages) != 1:
        return None
    source = passages[0]
    if re.search(r'\b(?:not|never|cannot|neither)\b', answer, re.I):
        return None
    q = question.casefold()
    a = compact_math(answer)
    s = compact_math(source)
    if ('first-order' in q or 'first order' in q) and 'linear' in q and ('differential equation' in q or 'ode' in q):
        normalized_answer = a.replace('′', "'")
        normalized_source = s.replace('′', "'")
        expression = "y'+p(t)y=g(t)"
        if expression in normalized_answer and expression in normalized_source:
            return 'The cited source and draft both explicitly contain the first-order linear equation.'
    if 'eigenvalue' in q and 'eigenvector' in q:
        required_words = all(word in answer.casefold() and word in source.casefold() for word in ('eigenvalue', 'eigenvector'))
        nonzero_a = bool(re.search(r'non[-\s]?zero', answer, re.I))
        nonzero_s = bool(re.search(r'non[-\s]?zero', source, re.I))
        equations = re.findall(r'([a-z][a-z]=λ[a-z])', a)
        if required_words and nonzero_a and nonzero_s and any(eq in s for eq in equations):
            return 'The cited source and draft both explicitly contain the nonzero eigenvector definition.'
    if 'big o' in q and re.search(r't\s*\(\s*n\s*\)', question, re.I):
        heading = source.split('Example:')[0]
        source_math = compact_math(heading)
        positives = (all(value in source_math for value in ('c>0', 'n0>0')) and
                     (all(value in a for value in ('c>0', 'n0>0')) or
                      ('positiveconstants' in a and re.search(r'positiveconstants(?:c(?:and|,)n0|n0(?:and|,)c)', a))))
        bounds = ('t(n)≤c*f(n)' in a or 't(n)≤cf(n)' in a) and 't(n)≤cf(n)' in source_math
        asymptotic = bool(re.search(r'(?:forall|all)n(?:>|≥|>=)n0', a)) and bool(re.search(r'(?:forall|all)n>n0', source_math))
        if 't(n)=o(f(n))' in a and 't(n)=o(f(n))' in source_math and positives and bounds and asymptotic and not re.search(r'0(?:≤|<|<=)t\(n\)', a):
            return 'The cited source and draft both explicitly contain the formal asymptotic bound.'
    return None


def explicit_question_coverage_issues(question, answer):
    """Require an explicit limit when the question expressly asks for a limit definition."""
    if re.search(r"\b(?:using|with|as|via)\s+(?:a\s+)?limit\b", question, re.I):
        if not re.search(r"\blimit\b|\\lim(?![A-Za-z])", answer, re.I):
            return ["The question asks for a limit, but the answer does not state one."]
    return []
