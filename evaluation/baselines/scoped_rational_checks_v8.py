"""Bounded rational comparison for explicitly scoped real scalars.

This detects structural comparison mismatches; it does not prove entailment.
"""
import re
from fractions import Fraction
from evaluation.baselines.safe_math_expressions_v8 import parse_expression, extract_comparisons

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

def _polynomial_signs(p):
    """Prove signs for sums of nonnegative even-power monomials."""
    if not p: return {0}
    if all(coefficient >= 0 and all(monomial.count(v) % 2 == 0 for v in set(monomial))
           for monomial, coefficient in p.items()):
        return {1} if p.get((), 0) > 0 else {0, 1}
    if all(coefficient <= 0 and all(monomial.count(v) % 2 == 0 for v in set(monomial))
           for monomial, coefficient in p.items()):
        return {-1} if p.get((), 0) < 0 else {-1, 0}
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


def _signs(n, names, conditions):
    if not n: raise Unknown()
    possible = {-1, 0, 1}
    try:
        polynomial = _poly(n, names)
        possible = _polynomial_signs(polynomial)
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
        if not c or not s or c[:2] != s[:2]: return result('unmatched')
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
