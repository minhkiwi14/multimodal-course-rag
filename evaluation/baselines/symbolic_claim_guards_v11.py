"""Conservative checks for a small subset of explicit mathematical claims."""
import copy
import re
from decimal import Decimal, InvalidOperation
from fractions import Fraction

from evaluation.baselines.scoped_rational_checks_v11 import inspect_scoped
from evaluation.baselines.safe_math_expressions_v11 import (comparison_operator_count, domain_covered, expression_prefix, expressions_distinct,
                                   expressions_equivalent, extract_comparisons, parse_expression)


_VAR = r'[A-Za-z][A-Za-z0-9_]*'
_FUNC = rf'{_VAR}\s*\(\s*{_VAR}\s*\)'
_NUMBER = r'[+\-−]?\d+(?:\.\d+)?'
_PRODUCT = rf'(?:(?:[A-Za-z]\d*|{_NUMBER})\s+{_FUNC}|(?:{_VAR}|{_NUMBER})\s*(?:times|×|\*)\s*{_FUNC})'
_EXPR = rf'(?:{_PRODUCT}|{_FUNC}|{_NUMBER}|{_VAR})'
_CLAIM_BOUND = re.compile(rf'(?<![A-Za-z0-9_])(?P<left>{_EXPR})\s+(?:to\s+be\s+|is\s+|are\s+)?(?P<relation>at\s+least|at\s+most|no\s+less\s+than|no\s+more\s+than)\s+(?P<right>{_EXPR})(?![A-Za-z0-9_])', re.I)
_SOURCE_BOUND = re.compile(rf'(?<![A-Za-z0-9_])(?P<left>{_EXPR})\s*(?P<relation>≤|≥|<=|>=|<|>|=)\s*(?P<right>{_EXPR})(?![A-Za-z0-9_])', re.I)
_TARGET = r'[+\-−]?(?:infinity\b|inf\b|∞|zero\b|\d+(?:\.\d+)?\s*/\s*[+\-−]?\d+(?:\.\d+)?|\d+(?:\.\d+)?)(?:\^(?:\{[+\-]\}|[+\-])|[⁺⁻]|[+\-](?=\s|[),.;]|$))?'
_LIMIT = re.compile(rf'(?<![A-Za-z0-9_])(?P<variable>{_VAR})\s*(?:→|->|approaches|tends\s+to|goes\s+to)\s*(?P<target>{_TARGET})(?![A-Za-z0-9_])(?!(?:\s*[/×*^]|\.\d|\s*[+\-]\s*[A-Za-z0-9_(]))', re.I)
_LIMIT_HEAD = re.compile(rf'(?<![A-Za-z0-9_])(?P<variable>{_VAR})\s*(?:→|->|approaches|tends\s+to|goes\s+to)\s*', re.I)


def _brace_group(text, start):
    if start >= len(text) or text[start] != '{': return None
    depth = 0
    for index in range(start, len(text)):
        if text[index] == '{': depth += 1
        elif text[index] == '}':
            depth -= 1
            if depth == 0: return text[start + 1:index], index + 1
        if depth > 12: return None
    return None


def _latex_fractions(text, depth=0):
    """Translate bounded balanced fraction groups without executing their contents."""
    if depth > 8 or len(text) > 50000: return text
    result = []; cursor = 0
    while True:
        match = re.search(r'\\(?:dfrac|tfrac|frac)(?![A-Za-z])\s*', text[cursor:])
        if not match:
            result.append(text[cursor:]); break
        start, end = cursor + match.start(), cursor + match.end()
        result.append(text[cursor:start])
        numerator = _brace_group(text, end)
        if numerator:
            next_start = numerator[1]
            while next_start < len(text) and text[next_start].isspace(): next_start += 1
            denominator = _brace_group(text, next_start)
        else:
            denominator = None
        if not denominator:
            result.append(text[start:end]); cursor = end; continue
        top = _latex_fractions(numerator[0], depth + 1)
        bottom = _latex_fractions(denominator[0], depth + 1)
        result.append(f'(({top})/({bottom}))'); cursor = denominator[1]
    return ''.join(result)


def _latex_limit_subscripts(text):
    result = []; cursor = 0
    while True:
        match = re.search(r'\\lim\s*_\s*', text[cursor:])
        if not match:
            result.append(text[cursor:]); break
        start, end = cursor + match.start(), cursor + match.end()
        result.append(text[cursor:start])
        group = _brace_group(text, end)
        if not group:
            result.append(text[start:end]); cursor = end; continue
        result.append('lim ' + group[0] + ' ;'); cursor = group[1]
    return ''.join(result)


def _normalize_notation(text):
    """Normalize selected operators for parsing; selected source text stays unchanged."""
    for old, new in [(r'\leq', '≤'), (r'\le', '≤'), (r'\geq', '≥'), (r'\ge', '≥'),
                     (r'\rightarrow', '→'), (r'\to', '→'), (r'\infty', '∞'), (r'\cdot', '×'),
                     (r'\neq', '≠'), (r'\ne', '≠'), (r'\left', ''), (r'\right', '')]:
        text = re.sub(re.escape(old) + r'(?![A-Za-z])', lambda _: new, text)
    text = _latex_fractions(text)
    text = _latex_limit_subscripts(text)
    return text


def _expression(text):
    text = text.strip().replace('−', '-')
    product = re.fullmatch(rf'(?P<factor>{_VAR}|{_NUMBER})(?:\s+|\s*(?:times|×|\*)\s*)(?P<function>{_FUNC})', text, re.I)
    if product:
        return re.sub(r'\s+', '', product['factor']) + '*' + re.sub(r'\s+', '', product['function'])
    return re.sub(r'\s+', '', text)


def _target(text):
    text = text.casefold().replace('−', '-').strip()
    if len(text) > 60: return None, ''
    side = ''
    side_match = re.search(r'(?:\^\{?([+\-])\}?|([⁺⁻])|([+\-]))$', text)
    if side_match:
        side = side_match.group(1) or side_match.group(3) or ('+' if side_match.group(2) == '⁺' else '-')
        text = text[:side_match.start()]
    if text in {'infinity', '+infinity', 'inf', '+inf', '∞', '+∞'}: return '+inf', side
    if text in {'-infinity', '-inf', '-∞'}: return '-inf', side
    if text == 'zero': return '0', side
    try:
        if '/' in text:
            numerator, denominator = (Decimal(part.strip()) for part in text.split('/'))
            value = Fraction(numerator) / Fraction(denominator)
        else:
            value = Fraction(Decimal(text))
        return str(value), side
    except (InvalidOperation, ValueError, ZeroDivisionError):
        return None, side


_ALLOWED = {'<': {'lt'}, '≤': {'lt', 'eq'}, '<=': {'lt', 'eq'}, '=': {'eq'},
            '>': {'gt'}, '≥': {'gt', 'eq'}, '>=': {'gt', 'eq'}}
_REVERSE = {'lt': 'gt', 'eq': 'eq', 'gt': 'lt'}


def _nonzero_scalars(text):
    """Read only explicit, locally scoped nonzero-scalar qualifiers."""
    qualifier = r'(?:for|where|assume|assuming|given)\s+(?:any\s+|a\s+)?'
    first = re.compile(rf'\b{qualifier}non[ -]?zero\s+(?:real\s+)?scalar\s+({_VAR})\b', re.I)
    second = re.compile(rf'\b{qualifier}(?:real\s+)?scalar\s+({_VAR})\s*(?:≠|!=)\s*0\b', re.I)
    result = set()
    for regex in (first, second):
        for match in regex.finditer(text):
            if re.search(r'\b(?:not|never|without|unless)\s+$', text[:match.start()], re.I):
                continue
            name = match.group(1)
            if re.search(rf'(?<![A-Za-z0-9_]){re.escape(name)}\s*=\s*0(?:\.0+)?(?![A-Za-z0-9_.]|\s*[+\-*/^])', text):
                continue
            result.add(name)
    return result


def _scalar_exclusions(text):
    """Read local explicit real-scalar exclusions such as 'for real scalar x with x ≠ 1'."""
    qualifier = r'(?:for|where|assume|assuming|given)\s+(?:any\s+|a\s+)?'
    numeric = r'[+\-−]?\d+(?:\.\d+)?(?:\s*/\s*[+\-−]?\d+(?:\.\d+)?)?'
    pattern = re.compile(rf'\b{qualifier}real\s+scalar\s+(?P<name>{_VAR})\s+(?:with|where|such\s+that)\s+(?P<subject>{_VAR})\s*(?:≠|!=)\s*(?P<value>{numeric})(?![A-Za-z0-9_.]|\s*[+\-*/^])', re.I)
    exclusions = set()
    for match in pattern.finditer(text):
        if match['name'] != match['subject'] or re.search(r'\b(?:not|never|without|unless)\s+$', text[:match.start()], re.I):
            continue
        try:
            if len(match['value']) > 60: continue
            pieces = match['value'].replace('−', '-').split('/')
            value = Fraction(Decimal(pieces[0].strip()))
            if len(pieces) == 2: value /= Fraction(Decimal(pieces[1].strip()))
        except (InvalidOperation, ValueError, ZeroDivisionError):
            continue
        if abs(value.numerator) > 10**12 or value.denominator > 10**12: continue
        if re.search(r'\bor\b', text, re.I):
            continue
        inconsistent = False
        for comparison in extract_comparisons(text):
            if comparison['relation'] != '=': continue
            name_node = ('name', match['name']); value_node = ('number', value)
            if ((comparison['left'], comparison['right']) == (name_node, value_node)
                    or (comparison['right'], comparison['left']) == (name_node, value_node)):
                inconsistent = True; break
        if not inconsistent: exclusions.add((match['name'], value))
    return exclusions


def _line_at(text, start):
    return text[text.rfind('\n', 0, start) + 1:text.find('\n', start) if '\n' in text[start:] else len(text)]


def _limit_observations(text):
    simple = list(_LIMIT.finditer(text))
    observations = [{'variable': item['variable'], 'target': _target(item['target']), 'text': item.group(0),
                     'start': item.start(), 'line': _line_at(text, item.start())} for item in simple]
    starts = {item.start() for item in simple}
    for head in _LIMIT_HEAD.finditer(text):
        if head.start() in starts: continue
        remainder = text[head.end():].split('\n', 1)[0]
        parsed = expression_prefix(remainder)
        if parsed:
            literal, expression = parsed
            target = str(expression[1]) if expression[0] == 'number' else ('symbolic', expression)
            observations.append({'variable': head['variable'], 'target': (target, ''),
                                 'text': head.group(0) + literal, 'start': head.start(),
                                 'line': _line_at(text, head.start())})
    return observations


def _target_relationship(left, right, assumptions, exclusions=frozenset()):
    """Compare targets; return equal, different, or unknown without guessing values."""
    if left is None or right is None: return 'unknown'
    symbolic_left = isinstance(left, tuple); symbolic_right = isinstance(right, tuple)
    if not symbolic_left and not symbolic_right:
        return 'equal' if left == right else 'different'
    def as_expression(value):
        if isinstance(value, tuple): return value[1]
        if value in {'+inf', '-inf'}: return None
        try: return ('number', Fraction(value))
        except (ValueError, ZeroDivisionError): return None
    a, b = as_expression(left), as_expression(right)
    if a is None or b is None: return 'unknown'
    if not domain_covered(a, assumptions, exclusions) or not domain_covered(b, assumptions, exclusions): return 'unknown'
    if expressions_equivalent(a, b, assumptions, exclusions): return 'equal'
    if expressions_distinct(a, b, assumptions, exclusions): return 'different'
    return 'unknown'


def _bound_relation(item):
    relation = item['relation']
    if item.re is _CLAIM_BOUND:
        return '≥' if re.fullmatch(r'at\s+least|no\s+less\s+than', relation, re.I) else '≤'
    return relation


def _simple_bound_matches(pattern, text):
    """Exclude matches embedded in larger arithmetic or nested expressions."""
    found = []
    for item in pattern.finditer(text):
        if re.search(r'[+−\-*/^×]\s*$', text[:item.start()]):
            continue
        if re.match(r'\s*[+−\-*/^×(]', text[item.end():]):
            continue
        found.append(item)
    return found


def inspect_symbolic_claim(claim, passage):
    """Report parsed comparisons and explicit issues, never a proof of support."""
    normalized_claim = _normalize_notation(claim)
    normalized_passage = _normalize_notation(passage)
    scoped = inspect_scoped(normalized_claim, normalized_passage)
    if scoped is not None:
        scoped['notation_normalized'] = normalized_claim != claim or normalized_passage != passage
        return scoped
    issues = []; matched = 0; unmatched = 0; ambiguous = 0; used_assumptions = set(); used_exclusions = set()
    evidence_bounds = _simple_bound_matches(_SOURCE_BOUND, normalized_passage) + _simple_bound_matches(_CLAIM_BOUND, normalized_passage)
    natural_bounds = _simple_bound_matches(_CLAIM_BOUND, normalized_claim)
    symbolic_bounds = _simple_bound_matches(_SOURCE_BOUND, normalized_claim)
    for item in natural_bounds + symbolic_bounds:
        requested = _ALLOWED[_bound_relation(item)]
        left, right = _expression(item['left']), _expression(item['right'])
        matching = []
        for bound in evidence_bounds:
            source_left, source_right = _expression(bound['left']), _expression(bound['right'])
            if (source_left, source_right) == (left, right):
                matching.append((bound, _ALLOWED[_bound_relation(bound)]))
            elif (source_left, source_right) == (right, left):
                matching.append((bound, {_REVERSE[x] for x in _ALLOWED[_bound_relation(bound)]}))
        if not matching:
            unmatched += 1; continue
        matched += 1
        possible = set.intersection(*(direction for _, direction in matching))
        if not possible:
            ambiguous += 1; continue
        if not possible.issubset(requested):
            issues.append({'kind': 'bound_direction_not_established', 'claim': item.group(0),
                           'evidence': [bound.group(0) for bound, _ in matching],
                           'reason': 'The cited relation does not establish the requested comparison.'})
    source_limits = _limit_observations(normalized_passage)
    claim_limits = _limit_observations(normalized_claim)
    for item in claim_limits:
        observed = [limit for limit in source_limits if limit['variable'] == item['variable']]
        if not observed:
            unmatched += 1; continue
        matched += 1
        requested_target, requested_side = item['target']
        comparisons = []
        for limit in observed:
            assumptions = _nonzero_scalars(item['line']) & _nonzero_scalars(limit['line'])
            exclusions = _scalar_exclusions(item['line']) & _scalar_exclusions(limit['line'])
            used_assumptions.update(assumptions)
            used_exclusions.update(exclusions)
            value, side = limit['target']
            relation = _target_relationship(requested_target, value, assumptions, exclusions)
            if relation == 'equal' and side and side != requested_side:
                relation = 'different'
            comparisons.append(relation)
        if 'equal' in comparisons:
            continue
        if 'unknown' in comparisons:
            ambiguous += 1
        else:
            issues.append({'kind': 'limit_target_not_established', 'claim': item['text'],
                           'evidence': [limit['text'] for limit in observed],
                           'reason': 'The cited passage does not establish this limit target and sidedness.'})
    recognized = len(natural_bounds) + len(symbolic_bounds) + len(claim_limits)
    advanced_used = 0
    if not claim_limits and len(natural_bounds) + len(symbolic_bounds) <= 1 and matched == 0:
        advanced_claims = extract_comparisons(normalized_claim)
        advanced_sources = extract_comparisons(normalized_passage)
        if len(advanced_claims) == 1:
            advanced_used = 1
            if recognized == 0: recognized = 1
            item = advanced_claims[0]
            advanced_matches = []
            for source in advanced_sources:
                assumptions = _nonzero_scalars(item['line']) & _nonzero_scalars(source['line'])
                exclusions = _scalar_exclusions(item['line']) & _scalar_exclusions(source['line'])
                if expressions_equivalent(source['left'], item['left'], assumptions, exclusions) and expressions_equivalent(source['right'], item['right'], assumptions, exclusions):
                    advanced_matches.append((source, _ALLOWED[source['relation']]))
                    used_assumptions.update(assumptions)
                    used_exclusions.update(exclusions)
                elif expressions_equivalent(source['left'], item['right'], assumptions, exclusions) and expressions_equivalent(source['right'], item['left'], assumptions, exclusions):
                    advanced_matches.append((source, {_REVERSE[x] for x in _ALLOWED[source['relation']]}))
                    used_assumptions.update(assumptions)
                    used_exclusions.update(exclusions)
            if advanced_matches:
                matched += 1
                if unmatched: unmatched -= 1
                possible = set.intersection(*(direction for _, direction in advanced_matches))
                if not possible:
                    ambiguous += 1
                elif not possible.issubset(_ALLOWED[item['relation']]):
                    issues.append({'kind': 'bound_direction_not_established', 'claim': item['text'],
                                   'evidence': [source['text'] for source, _ in advanced_matches],
                                   'reason': 'The cited relation does not establish the requested comparison.'})
            elif recognized == 1 and unmatched == 0:
                unmatched = 1
    unparsed_comparisons = max(0, comparison_operator_count(normalized_claim) - max(len(symbolic_bounds), advanced_used))
    if recognized and unparsed_comparisons:
        unmatched += unparsed_comparisons
    status = 'unrecognized' if not recognized else 'unmatched' if not matched else 'partial' if unmatched or ambiguous else 'checked'
    return {'status': status, 'recognized': recognized, 'matched': matched, 'unmatched': unmatched,
            'ambiguous': ambiguous, 'unparsed_comparisons': unparsed_comparisons,
            'shared_nonzero_scalar_assumptions': sorted(used_assumptions),
            'shared_real_scalar_exclusions': [{'variable': name, 'excluded': str(value)} for name, value in sorted(used_exclusions)],
            'notation_normalized': normalized_claim != claim or normalized_passage != passage,
            'issues': issues}


def symbolic_support_issues(claim, passage):
    """Flag explicit mismatches; a lack of flags never proves entailment."""
    return inspect_symbolic_claim(claim, passage)['issues']


def guard_selected_span(claim, decision, source_text=None):
    """Withhold accepted claims if explicit cited-source mathematics is mismatched."""
    result = copy.deepcopy(decision)
    span = result.get('selected_span')
    if not result.get('operational_accept'):
        return result
    passage = span['text'] if span else source_text
    if passage is None:
        result['symbolic_guard_scope'] = 'not checked: no selected span or source text'
        return result
    inspection = inspect_symbolic_claim(claim, passage)
    issues = inspection['issues']
    result['symbolic_guard_scope'] = 'selected_span' if span else 'full_cited_source'
    result['symbolic_guard_inspection'] = inspection
    result['symbolic_guard_issues'] = issues
    if issues:
        result.update(verdict='unclear', operational_accept=False,
                      reason='Explicit mathematical claim not established by cited text',
                      pre_symbolic_guard_verdict=decision['verdict'])
        result.pop('supporting_source_number', None)
        result.pop('supporting_evidence', None)
    return result
