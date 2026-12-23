"""Bounded rational comparison for explicitly scoped real scalars.

This detects structural comparison mismatches; it does not prove entailment.
"""
import re
from functools import lru_cache
from fractions import Fraction
from safe_math_expressions import parse_expression, extract_comparisons

_CONTEXT = re.compile(r'^\s*(?:for|where|assuming|assume|given)\s+real\s+scalars?\s+([A-Za-z][A-Za-z0-9_]*(?:\s*,\s*[A-Za-z][A-Za-z0-9_]*)*)\s+with\s+([^,\n]+),\s*(.+?)\s*$', re.I)
_COND = re.compile(r'^(.+?)\s*(!=|≠|<=|>=|≤|≥|<|>)\s*(.+)$')
_ALLOWED = {'<': {-1}, '≤': {-1, 0}, '<=': {-1, 0}, '=': {0}, '>': {1}, '≥': {0, 1}, '>=': {0, 1}}
_LIMIT = 10**12

class Unknown(Exception):
    pass

def _clean(p):
    p = {k: v for k, v in p.items() if v}
    if len(p) > 128 or any(abs(v.numerator) > _LIMIT or v.denominator > _LIMIT or len(k) > 12 for k, v in p.items()): raise Unknown()
    return p

def _add(a, b, sign=1):
    r = dict(a)
    for k, v in b.items(): r[k] = r.get(k, Fraction(0)) + sign*v
    return _clean(r)

def _mul(a, b):
    if len(a)*len(b) > 1024: raise Unknown()
    r = {}
    for ka, va in a.items():
        for kb, vb in b.items():
            k = tuple(sorted(ka + kb)); r[k] = r.get(k, Fraction(0)) + va*vb
    return _clean(r)

def _poly(n, variables):
    if not n: raise Unknown()
    t = n[0]
    if t == 'number': return _clean({(): n[1]})
    if t == 'name' and n[1] in variables: return {(n[1],): Fraction(1)}
    if t == 'neg': return _mul({(): Fraction(-1)}, _poly(n[1], variables))
    if t in ('add', 'sub'): return _add(_poly(n[1], variables), _poly(n[2], variables), 1 if t == 'add' else -1)
    if t == 'mul': return _mul(_poly(n[1], variables), _poly(n[2], variables))
    if t == 'div' and n[2][0] == 'number' and n[2][1]: return _mul(_poly(n[1], variables), {(): 1/n[2][1]})
    if t == 'pow' and n[2][1] > 0:
        result = {(): Fraction(1)}; p = _poly(n[1], variables)
        for _ in range(int(n[2][1])): result = _mul(result, p)
        return result
    raise Unknown()

def _key(p):
    if not p: raise Unknown()
    lead = p[sorted(p)[0]]
    return tuple(sorted((k, v/lead) for k, v in p.items())), (1 if lead > 0 else -1)

def _quadratic_minimum(p, variables, direction):
    """Return an exact global minimum for a definite quadratic, if proven."""
    count = len(variables)
    matrix = [[Fraction(direction)*p.get(tuple(sorted((x, y))), Fraction(0)) / (1 if x == y else 2)
               for y in variables] for x in variables]
    linear = [Fraction(direction)*p.get((x,), Fraction(0)) for x in variables]
    penalty = Fraction(0)
    for i in range(count):
        pivot = matrix[i][i]
        if pivot <= 0: return None
        penalty += linear[i]*linear[i]/pivot
        for j in range(i+1, count):
            factor = matrix[j][i]/pivot
            linear[j] -= factor*linear[i]
            for k in range(i+1, count): matrix[j][k] -= factor*matrix[i][k]
    return Fraction(direction)*p.get((), Fraction(0)) - penalty/4


def _polynomial_signs(p):
    """Prove signs for sums of nonnegative even-power monomials."""
    if not p: return {0}
    if all(coefficient >= 0 and all(monomial.count(v) % 2 == 0 for v in set(monomial))
           for monomial, coefficient in p.items()):
        return {1} if p.get((), 0) > 0 else {0, 1}
    if all(coefficient <= 0 and all(monomial.count(v) % 2 == 0 for v in set(monomial))
           for monomial, coefficient in p.items()):
        return {-1} if p.get((), 0) < 0 else {-1, 0}
    variables = {v for monomial in p for v in monomial}
    if len(variables) == 3 and all(len(m) <= 2 for m in p):
        for direction in (1, -1):
            minimum = _quadratic_minimum(p, sorted(variables), direction)
            if minimum is not None and minimum >= 0:
                return {direction} if minimum > 0 else {0, direction}
    if len(variables) == 2 and all(len(m) in (0, 2) for m in p):
        x, y = sorted(variables)
        a, b, c = p.get((x, x), 0), p.get((x, y), 0), p.get((y, y), 0)
        constant = p.get((), 0)
        if a >= 0 and c >= 0 and 4*a*c >= b*b and constant >= 0:
            return {1} if constant > 0 else {0, 1}
        if a <= 0 and c <= 0 and 4*a*c >= b*b and constant <= 0:
            return {-1} if constant < 0 else {-1, 0}
    if len(variables) == 2 and all(len(m) <= 2 for m in p):
        x, y = sorted(variables)
        a, b, c = p.get((x, x), 0), p.get((x, y), 0), p.get((y, y), 0)
        lx, ly, constant = p.get((x,), 0), p.get((y,), 0), p.get((), 0)
        determinant = 4*a*c - b*b
        if determinant > 0 and a != 0:
            extremum = constant - (c*lx*lx - b*lx*ly + a*ly*ly)/determinant
            if a > 0 and extremum >= 0: return {1} if extremum > 0 else {0, 1}
            if a < 0 and extremum <= 0: return {-1} if extremum < 0 else {-1, 0}
    if len(variables) == 1 and all(len(m) <= 2 for m in p):
        variable = next(iter(variables))
        a = p.get((variable, variable), Fraction(0))
        b = p.get((variable,), Fraction(0))
        c = p.get((), Fraction(0))
        if a:
            discriminant = b*b - 4*a*c
            if discriminant < 0: return {1 if a > 0 else -1}
            if discriminant == 0: return {0, 1} if a > 0 else {-1, 0}
    return {-1, 0, 1}


def _context(text):
    match = _CONTEXT.fullmatch(text)
    if not match: return None
    names = tuple(sorted(x.strip() for x in match[1].split(',')))
    if len(names) > 3 or len(set(names)) != len(names): raise Unknown()
    conditions = {}; parts = re.split(r'\s+and\s+', match[2], flags=re.I)
    if len(parts) > 6: raise Unknown()
    for part in parts:
        m = _COND.fullmatch(part.strip())
        if not m: raise Unknown()
        p = _add(_poly(parse_expression(m[1]), names), _poly(parse_expression(m[3]), names), -1)
        key, sign = _key(p); op = m[2]
        allowed = {'!=': {-1, 1}, '≠': {-1, 1}, '>': {1}, '<': {-1},
                   '>=': {0, 1}, '≥': {0, 1}, '<=': {-1, 0}, '≤': {-1, 0}}[op]
        if sign < 0: allowed = {-v for v in allowed}
        conditions[key] = conditions.get(key, {-1, 0, 1}) & allowed
    for key, allowed in list(conditions.items()):
        universal = _polynomial_signs(dict(key))
        allowed &= universal
        if not allowed: raise Unknown()
        if allowed == universal: del conditions[key]
        else: conditions[key] = frozenset(allowed)
    return names, conditions, match[3]


def _affine(p):
    """Return (variable, coefficient, constant) for one-variable affine polynomials."""
    variables = {v for monomial in p for v in monomial}
    if len(variables) != 1 or any(len(m) > 1 for m in p): return None
    variable = next(iter(variables))
    return variable, p[(variable,)], p.get((), Fraction(0))


def _intervals(conditions):
    """Canonicalize independent affine bounds and retain nonlinear constraints."""
    intervals = {}; other = {}
    for key, allowed in conditions.items():
        affine = _affine(dict(key))
        if not affine:
            other[key] = allowed; continue
        name, a, b = affine
        signs = set(allowed) if a > 0 else {-v for v in allowed}
        point = -b/a
        state = intervals.setdefault(name, [None, None, set()])
        lower, upper, excluded = state
        if signs in ({1}, {0, 1}, {0}):
            candidate = (point, 0 in signs)
            if lower is None or candidate[0] > lower[0]: lower = candidate
            elif candidate[0] == lower[0]: lower = (point, lower[1] and candidate[1])
        if signs in ({-1}, {-1, 0}, {0}):
            candidate = (point, 0 in signs)
            if upper is None or candidate[0] < upper[0]: upper = candidate
            elif candidate[0] == upper[0]: upper = (point, upper[1] and candidate[1])
        if signs == {-1, 1}: excluded.add(point)
        state[:2] = [lower, upper]
    for name, state in intervals.items():
        lower, upper, excluded = state
        if lower and lower[0] in excluded: lower = (lower[0], False)
        if upper and upper[0] in excluded: upper = (upper[0], False)
        if lower and upper and (lower[0] > upper[0] or (lower[0] == upper[0] and not (lower[1] and upper[1]))): raise Unknown()
        excluded = {x for x in excluded if (not lower or x > lower[0]) and (not upper or x < upper[0])}
        state[:] = [lower, upper, excluded]
    return intervals, other


def _domain_signature(conditions):
    intervals, other = _intervals(conditions)
    return (tuple(sorted((name, lower, upper, tuple(sorted(excluded))) for name, (lower, upper, excluded) in intervals.items())),
            tuple(sorted((key, tuple(sorted(values))) for key, values in other.items())))


def _affine_signs(p, conditions):
    affine = _affine(p)
    if not affine:
        if any(len(m) > 1 for m in p): return {-1, 0, 1}
        intervals, _ = _intervals(conditions)
        lower = (p.get((), Fraction(0)), True)
        upper = (p.get((), Fraction(0)), True)
        for monomial, coefficient in p.items():
            if not monomial: continue
            lo, hi, _ = intervals.get(monomial[0], [None, None, set()])
            low_bound, high_bound = (lo, hi) if coefficient > 0 else (hi, lo)
            lower = (lower[0] + coefficient*low_bound[0], lower[1] and low_bound[1]) if lower is not None and low_bound is not None else None
            upper = (upper[0] + coefficient*high_bound[0], upper[1] and high_bound[1]) if upper is not None and high_bound is not None else None
        positive = upper is None or upper[0] > 0
        negative = lower is None or lower[0] < 0
        zero = (lower is None or lower[0] < 0 or (lower[0] == 0 and lower[1])) and (upper is None or upper[0] > 0 or (upper[0] == 0 and upper[1]))
        return ({1} if positive else set()) | ({-1} if negative else set()) | ({0} if zero else set())
    name, a, b = affine
    intervals, _ = _intervals(conditions)
    lower, upper, excluded = intervals.get(name, [None, None, set()])
    point = -b/a
    positive = upper is None or upper[0] > point
    negative = lower is None or lower[0] < point
    zero = ((lower is None or point > lower[0] or (point == lower[0] and lower[1]))
            and (upper is None or point < upper[0] or (point == upper[0] and upper[1])) and point not in excluded)
    signs = ({1} if positive else set()) | ({-1} if negative else set()) | ({0} if zero else set())
    return signs if a > 0 else {-x for x in signs}


def _difference(p):
    """Represent a supported affine polynomial as scale*(u-v)+constant."""
    if any(len(m) > 1 for m in p): return None
    terms = [(m[0], v) for m, v in p.items() if m]
    b = p.get((), Fraction(0))
    if len(terms) == 1:
        name, coefficient = terms[0]
        return (name, '', coefficient, b) if coefficient > 0 else ('', name, -coefficient, b)
    if len(terms) == 2 and terms[0][1] == -terms[1][1]:
        positive = next(name for name, value in terms if value > 0)
        negative = next(name for name, value in terms if value < 0)
        return positive, negative, abs(terms[0][1]), b
    return None


def _difference_graph(conditions, names):
    """Close a bounded system of difference constraints using exact arithmetic."""
    nodes = ('',) + tuple(names)
    bounds = {(u, u): (Fraction(0), False) for u in nodes}
    residual = {}
    def update(u, v, value, strict):
        current = bounds.get((u, v))
        if current is None or value < current[0] or (value == current[0] and strict and not current[1]):
            bounds[u, v] = (value, strict)
    for key, allowed in conditions.items():
        shape = _difference(dict(key)); signs = set(allowed)
        if not shape or signs == {-1, 1}:
            residual[key] = allowed; continue
        u, v, scale, constant = shape
        threshold = -constant / scale
        if signs in ({-1}, {-1, 0}, {0}): update(u, v, threshold, signs == {-1})
        if signs in ({1}, {0, 1}, {0}): update(v, u, -threshold, signs == {1})
    for k in nodes:
        for i in nodes:
            for j in nodes:
                if (i, k) in bounds and (k, j) in bounds:
                    a, b = bounds[i, k], bounds[k, j]
                    update(i, j, a[0] + b[0], a[1] or b[1])
    for node in nodes:
        value, strict = bounds[node, node]
        if value < 0 or (value == 0 and strict): raise Unknown()
    return bounds, residual


def _difference_signs(p, bounds):
    shape = _difference(p)
    if not shape: return {-1, 0, 1}
    u, v, scale, constant = shape
    threshold = -constant/scale
    upper, lower = bounds.get((u, v)), bounds.get((v, u))
    positive = upper is None or upper[0] > threshold
    negative = lower is None or -lower[0] < threshold
    zero = ((upper is None or upper[0] > threshold or (upper[0] == threshold and not upper[1]))
            and (lower is None or -lower[0] < threshold or (-lower[0] == threshold and not lower[1])))
    return ({1} if positive else set()) | ({-1} if negative else set()) | ({0} if zero else set())


def _relational_domain_signature(conditions, names):
    bounds, residual = _difference_graph(conditions, names)
    # Disequalities already implied by strict bounds are redundant.
    for key, values in residual.items():
        if set(values) == {-1, 1} and _difference_signs(dict(key), bounds) == {0}: raise Unknown()
    residual = {key: values for key, values in residual.items()
                if not (set(values) == {-1, 1} and 0 not in _difference_signs(dict(key), bounds))}
    return tuple(sorted(bounds.items())), tuple(sorted((key, tuple(sorted(values))) for key, values in residual.items()))


def _linear_constraints(conditions, names):
    """Extract convex affine constraints; retain unsupported domain clauses."""
    constraints, residual = [], {}
    for key, allowed in conditions.items():
        p = dict(key); signs = set(allowed)
        if any(len(m) > 1 for m in p) or signs == {-1, 1}:
            residual[key] = allowed; continue
        coefficients = tuple(p.get((name,), Fraction(0)) for name in names)
        if not any(coefficients): residual[key] = allowed; continue
        constant = p.get((), Fraction(0))
        if signs in ({-1}, {-1, 0}, {0}): constraints.append((coefficients, -constant, signs == {-1}))
        if signs in ({1}, {0, 1}, {0}): constraints.append((tuple(-x for x in coefficients), constant, signs == {1}))
    return tuple(constraints), residual


@lru_cache(maxsize=4096)
def _linear_feasible(constraints, dimensions):
    """Bounded Fourier-Motzkin elimination; no approximate arithmetic."""
    rows = list(constraints)
    for dimension in range(dimensions):
        positive, negative, zero = [], [], []
        for coeff, bound, strict in rows:
            value = coeff[dimension]
            (positive if value > 0 else negative if value < 0 else zero).append((coeff, bound, strict))
        if len(positive)*len(negative) + len(zero) > 128: raise Unknown()
        merged = list(zero)
        for a, ba, sa in positive:
            for b, bb, sb in negative:
                pa, pb = -b[dimension], a[dimension]
                coeff = tuple(pa*x + pb*y for x, y in zip(a, b)); bound = pa*ba + pb*bb
                if any(abs(x.numerator) > 10**30 or x.denominator > 10**30 for x in (*coeff, bound)): raise Unknown()
                merged.append((coeff, bound, sa or sb))
        dedup = {}
        for coeff, bound, strict in merged:
            nonzero = next((abs(x) for x in coeff if x), None)
            if nonzero:
                coeff = tuple(x/nonzero for x in coeff); bound /= nonzero
            current = dedup.get(coeff)
            if current is None or bound < current[0] or (bound == current[0] and strict and not current[1]): dedup[coeff] = (bound, strict)
        rows = [(coeff, bound, strict) for coeff, (bound, strict) in dedup.items()]
    return all(any(coeff) or bound > 0 or (bound == 0 and not strict) for coeff, bound, strict in rows)


def _linear_signs(p, conditions, names):
    if any(len(m) > 1 for m in p): return {-1, 0, 1}
    coefficients = tuple(p.get((name,), Fraction(0)) for name in names)
    constant = p.get((), Fraction(0)); constraints, _ = _linear_constraints(conditions, names)
    if not _linear_feasible(constraints, len(names)): raise Unknown()
    negative = (coefficients, -constant, True)
    positive = (tuple(-x for x in coefficients), constant, True)
    nonpositive = (coefficients, -constant, False)
    nonnegative = (tuple(-x for x in coefficients), constant, False)
    return ({-1} if _linear_feasible(constraints + (negative,), len(names)) else set()) | ({1} if _linear_feasible(constraints + (positive,), len(names)) else set()) | ({0} if _linear_feasible(constraints + (nonpositive, nonnegative), len(names)) else set())


def _domains_equal(left, right, names):
    # Keep the fast difference-constraint check and its contradiction detection.
    left_signature = _relational_domain_signature(left, names)
    right_signature = _relational_domain_signature(right, names)
    first, first_residual = _linear_constraints(left, names)
    second, second_residual = _linear_constraints(right, names)
    if not _linear_feasible(first, len(names)) or not _linear_feasible(second, len(names)): raise Unknown()
    for conditions, residual in ((left, first_residual), (right, second_residual)):
        for key, signs in residual.items():
            if set(signs) == {-1, 1} and _linear_signs(dict(key), conditions, names) == {0}: raise Unknown()
    if left_signature == right_signature: return True
    def needed(conditions, residual):
        return {key: signs for key, signs in residual.items()
                if not (set(signs) == {-1, 1} and 0 not in _linear_signs(dict(key), conditions, names))}
    if needed(left, first_residual) != needed(right, second_residual): return False
    def entails(given, wanted):
        for coefficients, bound, strict in wanted:
            opposite = (tuple(-x for x in coefficients), -bound, not strict)
            if _linear_feasible(given + (opposite,), len(names)): return False
        return True
    return entails(first, second) and entails(second, first)


def _signs(n, names, conditions):
    if not n: raise Unknown()
    possible = {-1, 0, 1}
    try:
        polynomial = _poly(n, names)
        bounds, _ = _difference_graph(conditions, names)
        possible = _polynomial_signs(polynomial) & _affine_signs(polynomial, conditions) & _difference_signs(polynomial, bounds) & _linear_signs(polynomial, conditions, names)
        if polynomial:
            key, sign = _key(polynomial)
            if key in conditions:
                constrained = set(conditions[key])
                if sign < 0: constrained = {-v for v in constrained}
                possible &= constrained
    except Unknown:
        pass
    t = n[0]
    if t == 'number': structural = {0 if not n[1] else (1 if n[1] > 0 else -1)}
    elif t == 'name':
        if n[1] not in names: raise Unknown()
        structural = {-1, 0, 1}
    elif t == 'neg': structural = {-v for v in _signs(n[1], names, conditions)}
    elif t == 'mul' and n[1] == n[2]: structural = {a*a for a in _signs(n[1], names, conditions)}
    elif t == 'mul': structural = {a*b for a in _signs(n[1], names, conditions) for b in _signs(n[2], names, conditions)}
    elif t == 'pow' and n[2][1] > 0:
        exponent = int(n[2][1]); structural = {v**exponent for v in _signs(n[1], names, conditions)}
    elif t in ('add', 'sub'):
        left, right = _signs(n[1], names, conditions), _signs(n[2], names, conditions)
        if t == 'sub': right = {-v for v in right}
        structural = set()
        for a in left:
            for b in right:
                if a == 0: structural.add(b)
                elif b == 0 or a == b: structural.add(a)
                else: structural.update((-1, 0, 1))
    else: raise Unknown()
    result = possible & structural
    if not result: raise Unknown()
    return result


def _nonzero(n, names, conditions):
    try: return 0 not in _signs(n, names, conditions)
    except Unknown: return False

def _rational(n, names, conditions):
    if not n: raise Unknown()
    t=n[0]; one={(): Fraction(1)}
    if t in ('number', 'name'): return _poly(n, names), one
    if t == 'neg':
        a,b=_rational(n[1],names,conditions); return _mul({(): Fraction(-1)},a),b
    if t == 'pow':
        if n[2][1] <= 0: raise Unknown()
        a,b=_rational(n[1],names,conditions); x,y=one,one
        for _ in range(int(n[2][1])): x,y=_mul(x,a),_mul(y,b)
        return x,y
    if t not in ('add','sub','mul','div'): raise Unknown()
    a,b=_rational(n[1],names,conditions); c,d=_rational(n[2],names,conditions)
    if t == 'div':
        if not _nonzero(n[2], names, conditions): raise Unknown()
        return _mul(a,d),_mul(b,c)
    if t == 'mul': return _mul(a,c),_mul(b,d)
    return _add(_mul(a,d),_mul(c,b),1 if t == 'add' else -1),_mul(b,d)

def _same(a,b,names,conditions):
    an,ad=_rational(a,names,conditions); bn,bd=_rational(b,names,conditions)
    return _mul(an,bd) == _mul(bn,ad)

def inspect_scoped(claim, passage):
    """Return None outside this narrowly scoped extension, otherwise a result."""
    # Old one-variable exclusions remain with the existing checker.
    potential = bool(re.search(r'real\s+scalars\s+[^\n]+\bwith\b', claim, re.I) or re.search(r'real\s+scalar\s+[^\n]+\bwith\b[^,\n]*(?:[<>≤≥]|\*|\^)', claim, re.I))
    if not potential and re.search(r'real\s+scalar\s+([A-Za-z][A-Za-z0-9_]*)\s+with\s+\1\s*(?:!=|≠)\s*0\s*,', claim, re.I):
        potential = bool(re.search(r'[,][^\n]*(?:\*|\^)', claim))
    if not potential or '/' not in claim + passage: return None
    def result(status, issue=None):
        return {'status': status, 'recognized': 1, 'matched': int(status == 'checked'), 'unmatched': int(status == 'unmatched'), 'ambiguous': int(status == 'partial'), 'unparsed_comparisons': 0, 'shared_nonzero_scalar_assumptions': [], 'shared_real_scalar_exclusions': [], 'notation_normalized': False, 'issues': [issue] if issue else [], 'scoped_rational': True}
    try:
        c, s = _context(claim), _context(passage)
        if not c or not s or c[0] != s[0] or not _domains_equal(c[1], s[1], c[0]): return result('unmatched')
        cb, sb = extract_comparisons(c[2]), extract_comparisons(s[2])
        if len(cb) != 1 or len(sb) != 1: return result('unmatched')
        if re.sub(r'\s+', '', cb[0]['text']) != re.sub(r'\s+', '', c[2]) or re.sub(r'\s+', '', sb[0]['text']) != re.sub(r'\s+', '', s[2]): return result('unmatched')
        a,b=cb[0],sb[0]; names,conditions=c[:2]
        if _same(a['left'],b['left'],names,conditions) and _same(a['right'],b['right'],names,conditions): directions=_ALLOWED[b['relation']]
        elif _same(a['left'],b['right'],names,conditions) and _same(a['right'],b['left'],names,conditions): directions={-x for x in _ALLOWED[b['relation']]}
        else: return result('unmatched')
        if not directions.issubset(_ALLOWED[a['relation']]):
            return result('checked', {'kind':'bound_direction_not_established', 'claim':a['text'], 'evidence':[b['text']], 'reason':'The cited relation does not establish the requested comparison.'})
        return result('checked')
    except (Unknown, ValueError, ZeroDivisionError, RecursionError, KeyError, TypeError): return result('partial')
