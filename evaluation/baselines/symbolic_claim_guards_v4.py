"""Conservative checks for a small subset of explicit mathematical claims."""
import copy
import re
from decimal import Decimal, InvalidOperation
from fractions import Fraction

from evaluation.baselines.safe_math_expressions_v4 import comparison_operator_count, expressions_equivalent, extract_comparisons, numeric_expression_prefix, parse_expression


_VAR = r'[A-Za-z][A-Za-z0-9_]*'
_FUNC = rf'{_VAR}\s*\(\s*{_VAR}\s*\)'
_NUMBER = r'[+\-−]?\d+(?:\.\d+)?'
_PRODUCT = rf'(?:(?:[A-Za-z]\d*|{_NUMBER})\s+{_FUNC}|(?:{_VAR}|{_NUMBER})\s*(?:times|×|\*)\s*{_FUNC})'
_EXPR = rf'(?:{_PRODUCT}|{_FUNC}|{_NUMBER}|{_VAR})'
_CLAIM_BOUND = re.compile(rf'(?<![A-Za-z0-9_])(?P<left>{_EXPR})\s+(?:to\s+be\s+|is\s+|are\s+)?(?P<relation>at\s+least|at\s+most|no\s+less\s+than|no\s+more\s+than)\s+(?P<right>{_EXPR})(?![A-Za-z0-9_])', re.I)
_SOURCE_BOUND = re.compile(rf'(?<![A-Za-z0-9_])(?P<left>{_EXPR})\s*(?P<relation>≤|≥|<=|>=|<|>|=)\s*(?P<right>{_EXPR})(?![A-Za-z0-9_])', re.I)
_TARGET = r'[+\-−]?(?:infinity\b|inf\b|∞|zero\b|\d+(?:\.\d+)?\s*/\s*[+\-−]?\d+(?:\.\d+)?|\d+(?:\.\d+)?)(?:\^(?:\{[+\-]\}|[+\-])|[⁺⁻]|[+\-](?=\s|[),.;]|$))?'
_LIMIT = re.compile(rf'(?<![A-Za-z0-9_])(?P<variable>{_VAR})\s*(?:→|->|approaches|tends\s+to|goes\s+to)\s*(?P<target>{_TARGET})(?![A-Za-z0-9_])(?!(?:\s*[/×*^]|\.\d|\s*[+\-]\s*\d))', re.I)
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
                     (r'\left', ''), (r'\right', '')]:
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


def _limit_observations(text):
    simple = list(_LIMIT.finditer(text))
    observations = [{'variable': item['variable'], 'target': _target(item['target']), 'text': item.group(0),
                     'start': item.start()} for item in simple]
    starts = {item.start() for item in simple}
    for head in _LIMIT_HEAD.finditer(text):
        if head.start() in starts: continue
        remainder = text[head.end():].split('\n', 1)[0]
        parsed = numeric_expression_prefix(remainder)
        if parsed:
            literal, expression = parsed
            observations.append({'variable': head['variable'], 'target': (str(expression[1]), ''),
                                 'text': head.group(0) + literal, 'start': head.start()})
    return observations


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
    issues = []; matched = 0; unmatched = 0; ambiguous = 0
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
        candidates = [limit['target'] for limit in observed]
        if requested_target is None or not any(value is not None for value, _ in candidates):
            ambiguous += 1; continue
        establishes_target = any(value == requested_target and (not side or side == requested_side)
                                 for value, side in candidates)
        if not establishes_target:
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
                if expressions_equivalent(source['left'], item['left']) and expressions_equivalent(source['right'], item['right']):
                    advanced_matches.append((source, _ALLOWED[source['relation']]))
                elif expressions_equivalent(source['left'], item['right']) and expressions_equivalent(source['right'], item['left']):
                    advanced_matches.append((source, {_REVERSE[x] for x in _ALLOWED[source['relation']]}))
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
