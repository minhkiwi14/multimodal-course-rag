"""Bounded, non-evaluating parsing of simple scalar comparison expressions."""
import ast
import re
from fractions import Fraction

_OP = re.compile(r'<=|>=|≤|≥|(?<!-)[<>]|(?<![<>=])=(?![=])')
_ARITHMETIC_END = re.compile(r'[+−\-*/^×]\s*$')
_ARITHMETIC_START = re.compile(r'^\s*[+−\-*/^×(]')
_LIMIT = 10**12


def comparison_operator_count(text):
    """Count simple comparison operators without treating arrow notation as greater-than."""
    return len(_OP.findall(text))


def parse_expression(text):
    """Return a bounded structural representation; never evaluate input code."""
    text = text.strip().replace('−', '-').replace('×', '*').replace('^', '**')
    if not text or len(text) > 180: return None
    try:
        tree = ast.parse(text, mode='eval')
        if sum(1 for _ in ast.walk(tree)) > 80: return None

        def visit(node):
            if isinstance(node, ast.Name):
                if len(node.id) > 30 or node.id.startswith('_'): raise ValueError('Invalid name')
                return ('name', node.id)
            if isinstance(node, ast.Constant) and type(node.value) in (int, float):
                literal = ast.get_source_segment(text, node)
                if len(literal) > 24 or not re.fullmatch(r'\d+(?:\.\d+)?', literal):
                    raise ValueError('Unsupported numeric literal')
                number = Fraction(literal)
                if abs(number.numerator) > _LIMIT or number.denominator > _LIMIT: raise ValueError('Number too large')
                return ('number', number)
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id != 'O' and len(node.args) == 1 and not node.keywords:
                return ('call', node.func.id, visit(node.args[0]))
            if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
                arg = visit(node.operand)
                if isinstance(node.op, ast.UAdd): return arg
                return ('number', -arg[1]) if arg[0] == 'number' else ('neg', arg)
            if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow)):
                left, right = visit(node.left), visit(node.right)
                if isinstance(node.op, ast.Pow):
                    if right[0] != 'number' or right[1].denominator != 1 or not 0 <= right[1] <= 6:
                        raise ValueError('Unsupported exponent')
                if left[0] == right[0] == 'number':
                    a, b = left[1], right[1]
                    if isinstance(node.op, ast.Add): value = a + b
                    elif isinstance(node.op, ast.Sub): value = a - b
                    elif isinstance(node.op, ast.Mult): value = a * b
                    elif isinstance(node.op, ast.Div): value = a / b
                    else: value = a ** int(b)
                    if abs(value.numerator) > _LIMIT or value.denominator > _LIMIT: raise ValueError('Result too large')
                    return ('number', value)
                op = {ast.Add: 'add', ast.Sub: 'sub', ast.Mult: 'mul', ast.Div: 'div', ast.Pow: 'pow'}[type(node.op)]
                return (op, left, right)
            raise ValueError('Unsupported expression')

        return visit(tree.body)
    except (SyntaxError, ValueError, TypeError, ZeroDivisionError, OverflowError, RecursionError):
        return None


def _polynomial(expression):
    """Canonicalize bounded polynomial operations without reordering symbolic factors."""
    def clean(poly):
        result = {key: value for key, value in poly.items() if value}
        if len(result) > 128 or any(abs(v.numerator) > _LIMIT or v.denominator > _LIMIT for v in result.values()):
            raise ValueError('Polynomial is too large')
        return result

    def add(left, right, sign=1):
        result = dict(left)
        for key, value in right.items(): result[key] = result.get(key, Fraction(0)) + sign * value
        return clean(result)

    def multiply(left, right):
        result = {}
        if len(left) * len(right) > 256: raise ValueError('Polynomial expansion too large')
        for a, x in left.items():
            for b, y in right.items(): result[a + b] = result.get(a + b, Fraction(0)) + x * y
        return clean(result)

    def visit(node):
        kind = node[0]
        if kind == 'number': return {(): node[1]} if node[1] else {}
        if kind == 'name': return {(('name', node[1]),): Fraction(1)}
        if kind == 'call':
            argument = canonical_polynomial(node[2])
            if argument is None: raise ValueError('Unsupported function argument')
            return {(('call', node[1], argument),): Fraction(1)}
        if kind == 'neg': return {key: -value for key, value in visit(node[1]).items()}
        left, right = visit(node[1]), visit(node[2])
        if kind == 'add': return add(left, right)
        if kind == 'sub': return add(left, right, -1)
        if kind == 'mul': return multiply(left, right)
        if kind == 'div':
            if len(right) != 1 or () not in right or not right[()]: raise ValueError('Variable or zero denominator')
            return clean({key: value / right[()] for key, value in left.items()})
        if kind == 'pow':
            if len(right) != 1 or () not in right or right[()].denominator != 1: raise ValueError('Invalid power')
            power = int(right[()])
            if not 1 <= power <= 6: raise ValueError('Unsupported symbolic power')
            result = {(): Fraction(1)}
            for _ in range(power): result = multiply(result, left)
            return result
        raise ValueError('Unsupported operation')

    return visit(expression)


def canonical_polynomial(expression):
    try:
        return tuple(sorted(_polynomial(expression).items(), key=lambda item: repr(item[0])))
    except (ValueError, OverflowError, ZeroDivisionError, RecursionError):
        return None


def expressions_equivalent(left, right):
    """Check structural or bounded polynomial equality without domain-changing cancellation."""
    if left is None or right is None: return False
    if left == right: return True
    a, b = canonical_polynomial(left), canonical_polynomial(right)
    return a is not None and b is not None and a == b


def _left_expression(text):
    text = text.rstrip()
    for start in range(len(text)):
        if start and (text[start - 1].isalnum() or text[start - 1] == '_'): continue
        if _ARITHMETIC_END.search(text[:start]): continue
        if re.search(r'(?<!\w)(?:[A-Za-z]\d*|\d+(?:\.\d+)?)\s+$', text[:start]): continue
        parsed = parse_expression(text[start:])
        if parsed is not None: return text[start:], parsed
    return None


def _right_expression(text):
    text = text.lstrip()
    for end in range(len(text), 0, -1):
        if end < len(text) and (text[end].isalnum() or text[end] == '_'): continue
        if _ARITHMETIC_START.match(text[end:]): continue
        if re.match(r'^\s+[A-Za-z]\w*\s*\(', text[end:]): continue
        parsed = parse_expression(text[:end])
        if parsed is not None: return text[:end], parsed
    return None


def numeric_expression_prefix(text):
    """Return a bounded constant-expression prefix, if present."""
    result = _right_expression(text)
    if not result or result[1][0] != 'number': return None
    return result


def extract_comparisons(text):
    """Extract comparisons per line; unsupported or oversized operands are skipped."""
    found = []
    for line in text.splitlines():
        if len(line) > 1000: continue
        for match in _OP.finditer(line):
            left = _left_expression(line[:match.start()]); right = _right_expression(line[match.end():])
            if left and right:
                found.append({'left': left[1], 'right': right[1], 'relation': match.group(),
                              'text': left[0] + match.group() + right[0]})
    return found
