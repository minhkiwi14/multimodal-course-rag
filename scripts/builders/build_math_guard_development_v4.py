"""Version the math set for fractional limits and bounded compound expressions."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OLD = ROOT / 'evaluation/math_guard_development_v3.json'
OUT = ROOT / 'evaluation/math_guard_development_v4.json'
ADDITIONS = [
    ('fraction_01', 'x→1/2', 'x→0.5', 'no_flag', 'One half equals 0.5.'),
    ('fraction_02', 'x→1/2', 'x→0', 'flag', 'One half and zero are different targets.'),
    ('fraction_03', r'\lim_{x\to\frac{1}{2}}', 'x→0.5', 'no_flag', 'LaTeX one half and 0.5 are the same target.'),
    ('fraction_04', 'x→-1/2', 'x→1/2', 'flag', 'The signed fractional targets differ.'),
    ('fraction_05', 'x→1/0', 'x→0', 'ambiguous', 'A zero denominator is invalid and must not be treated as a known target.'),
    ('fraction_06', 'x→(1+1)/4', 'x→0', 'unrecognized', 'Compound limit targets remain outside the limited fraction syntax.'),
    ('nested_01', 'f(g(x)) ≥ h(x)', 'f(g(x)) ≤ h(x)', 'flag', 'An upper bound alone does not establish a lower bound.'),
    ('nested_02', 'h(x) ≥ f(g(x))', 'f(g(x)) ≤ h(x)', 'no_flag', 'The reversed comparison is equivalent.'),
    ('nested_03', 'f(g(x)) ≤ h(x)', 'f(k(x)) ≤ h(x)', 'unmatched', 'Different nested functions are not equivalent.'),
    ('arith_01', 'x > 3+1', 'x ≤ 4', 'flag', 'The constant arithmetic evaluates to the same bound with opposite direction.'),
    ('arith_02', 'x ≤ 3+1', 'x ≤ 4', 'no_flag', 'The numeric expressions are equal.'),
    ('arith_03', 'x+y ≥ 3', 'x+y ≤ 3', 'flag', 'The same compound left side has an opposite bound.'),
    ('arith_04', 'x+y ≤ 3', 'x+y ≤ 3', 'no_flag', 'Identical compound comparisons.'),
    ('arith_05', 'y+x ≤ 3', 'x+y ≤ 3', 'unmatched', 'Algebraic reordering is intentionally not inferred.'),
    ('arith_06', '(x-y) ≥ 0', 'x-y ≤ 0', 'flag', 'Same structural difference with opposite bounds.'),
    ('arith_07', 'x ≤ 2*(1+1)', 'x ≤ 4', 'no_flag', 'Bounded constant arithmetic evaluates to four.'),
    ('arith_08', 'x ≤ 1/0', 'x ≤ 4', 'unrecognized', 'Division by zero is invalid, not an integer bound.'),
    ('arith_09', "x ≤ __import__('os').system('echo unsafe')", 'x ≤ 4', 'unrecognized', 'Executable-looking input is not a mathematical expression.'),
    ('arith_10', 'T(n) = O(f(n))', 'x ≤ 4', 'unrecognized', 'Big O is not treated as a scalar function call.'),
]


def main():
    if OUT.exists(): raise FileExistsError(f'Refusing to overwrite {OUT}')
    data = json.loads(OLD.read_text(encoding='utf-8'))
    updates = {'syn_23': 'flag', 'composite_01': 'no_flag', 'composite_02': 'unmatched', 'composite_03': 'unmatched'}
    for case in data['cases']:
        if case['id'] in updates:
            case['expected'] = updates[case['id']]
            case['rationale'] = 'Updated for explicit fractional and structural-expression support.'
    calculus = next(c for c in data['cases'] if c['id'] == 'src_limit_01')
    for id, claim, expected in [('source_fraction_01', 'h→1/2', 'flag'),
                                ('source_fraction_02', r'\lim_{h\to\frac{1}{2}}', 'flag')]:
        case = dict(calculus); case.update(id=id, claim=claim, expected=expected,
                                           rationale='The course derivative definition takes h to zero, not one half.')
        data['cases'].append(case)
    for id, claim, passage, expected, note in ADDITIONS:
        data['cases'].append({'id': id, 'claim': claim, 'passage': passage, 'expected': expected,
                              'rationale': note, 'origin': 'synthetic',
                              'passage_sha256': hashlib.sha256(passage.encode('utf-8')).hexdigest()})
    data.update(id='math_guard_development_v4', parent_dataset_sha256=hashlib.sha256(OLD.read_bytes()).hexdigest(),
                description='Version 3 updated and expanded with fractional, nested and compound-expression cases.')
    OUT.write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(f'Created {OUT} with {len(data["cases"])} cases')


if __name__ == '__main__': main()
