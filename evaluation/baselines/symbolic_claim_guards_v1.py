"""Conservative checks for a small subset of explicit mathematical claims."""
import copy
import re
from decimal import Decimal, InvalidOperation


_VAR = r'[A-Za-z][A-Za-z0-9_]*'
_FUNC = rf'{_VAR}\s*\(\s*{_VAR}\s*\)'
_RHS = rf'(?:{_VAR}\s*(?:times|×|\*)?\s*)?{_FUNC}'
_CLAIM_BOUND = re.compile(rf'(?P<left>{_FUNC})\s+(?:to\s+be\s+|is\s+|are\s+)?(?P<relation>at\s+least|at\s+most|no\s+less\s+than|no\s+more\s+than)\s+(?P<right>{_RHS})', re.I)
_SOURCE_BOUND = re.compile(rf'(?P<left>{_FUNC})\s*(?P<relation>≤|≥|<=|>=|<|>|=)\s*(?P<right>{_RHS})', re.I)
_TARGET = r'[+\-−]?(?:infinity\b|inf\b|∞|zero\b|\d+(?:\.\d+)?)'
_LIMIT = re.compile(rf'(?<![A-Za-z0-9_])(?P<variable>{_VAR})\s*(?:→|->|approaches|tends\s+to|goes\s+to)\s*(?P<target>{_TARGET})', re.I)


def _expression(text):
    return re.sub(r'\s+|\btimes\b|[×*]', '', text.casefold())


def _target(text):
    text = text.casefold().replace('−', '-').strip()
    if text in {'infinity', '+infinity', 'inf', '+inf', '∞', '+∞'}: return '+inf'
    if text in {'-infinity', '-inf', '-∞'}: return '-inf'
    if text == 'zero': return '0'
    try:
        value = Decimal(text)
        return '0' if value == 0 else str(value.normalize())
    except InvalidOperation:
        return text


def symbolic_support_issues(claim, passage):
    """Flag explicit mismatches; a lack of flags never proves entailment."""
    issues = []
    evidence_bounds = list(_SOURCE_BOUND.finditer(passage))
    for item in _CLAIM_BOUND.finditer(claim):
        requested = 'lower' if re.fullmatch(r'at\s+least|no\s+less\s+than', item['relation'], re.I) else 'upper'
        matching = [bound for bound in evidence_bounds
                    if _expression(bound['left']) == _expression(item['left'])
                    and _expression(bound['right']) == _expression(item['right'])]
        directions = set()
        for bound in matching:
            relation = bound['relation']
            directions.add('equal' if relation == '=' else 'upper' if relation in {'≤', '<=', '<'} else 'lower')
        if matching and requested not in directions and 'equal' not in directions:
            issues.append({'kind': 'bound_direction_not_established', 'claim': item.group(0),
                           'evidence': [bound.group(0) for bound in matching],
                           'reason': 'The cited relation gives the opposite bound direction; it does not establish the requested bound.'})
    source_limits = list(_LIMIT.finditer(passage))
    for item in _LIMIT.finditer(claim):
        observed = [limit for limit in source_limits if limit['variable'].casefold() == item['variable'].casefold()]
        if observed and _target(item['target']) not in {_target(limit['target']) for limit in observed}:
            issues.append({'kind': 'limit_target_not_established', 'claim': item.group(0),
                           'evidence': [limit.group(0) for limit in observed],
                           'reason': 'The cited passage states a different limit target for this variable.'})
    return issues


def guard_selected_span(claim, decision):
    """Withhold a newly accepted span if an explicit mathematical mismatch is found."""
    result = copy.deepcopy(decision)
    span = result.get('selected_span')
    if not result.get('operational_accept') or not span:
        return result
    issues = symbolic_support_issues(claim, span['text'])
    result['symbolic_guard_issues'] = issues
    if issues:
        result.update(verdict='unclear', operational_accept=False,
                      reason='Explicit mathematical claim not established by selected passage',
                      pre_symbolic_guard_verdict=decision['verdict'])
        result.pop('supporting_source_number', None)
        result.pop('supporting_evidence', None)
    return result
