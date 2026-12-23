"""Version math development cases for nested fractions and bounded equivalence."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OLD = ROOT / 'evaluation/math_guard_development_v5.json'
OUT = ROOT / 'evaluation/math_guard_development_v6.json'
ADDITIONS = [
    ('target_01', 'x→(1+1)/4', 'x→0.5', 'no_flag', 'The bounded constant expression equals one half.'),
    ('target_02', 'x→(1+1)/4', 'x→0', 'flag', 'One half and zero are different targets.'),
    ('target_03', r'\lim_{x\to\frac{1+1}{4}}', 'x→0.5', 'no_flag', 'The LaTeX fraction equals one half.'),
    ('target_04', r'\lim_{x\to\frac{1+1}{4}}', 'x→0', 'flag', 'The fractional target is not zero.'),
    ('target_05', r'\lim_{x\to\frac{1}{\frac{2}{3}}}', 'x→1.5', 'no_flag', 'The nested constant fraction equals three halves.'),
    ('target_06', r'\lim_{x\to\frac{1}{\frac{2}{3}}}', 'x→0', 'flag', 'Three halves and zero differ.'),
    ('target_07', 'x→(1/0)', 'x→0', 'unrecognized', 'An undefined compound target must not be partially parsed.'),
    ('target_08', 'x→(1/x)', 'x→0', 'unrecognized', 'A symbolic target is not a bounded numeric constant.'),
    ('equiv_01', 'x+y ≤ 3', 'y+x ≤ 3', 'no_flag', 'Addition can be reordered.'),
    ('equiv_02', 'x+y ≥ 3', 'y+x ≤ 3', 'flag', 'Equivalent left sides have opposite bounds.'),
    ('equiv_03', 'x*(y+1) ≤ 2', 'x*y+x ≤ 2', 'no_flag', 'Distributivity preserves symbolic factor order.'),
    ('equiv_04', 'x*(y+1) ≥ 2', 'x*y+x ≤ 2', 'flag', 'Equivalent left sides have opposite bounds.'),
    ('equiv_05', 'x*y ≤ 2', 'y*x ≤ 2', 'unmatched', 'Symbolic multiplication order is not assumed commutative.'),
    ('equiv_06', 'x/x = 1', '1 = 1', 'unmatched', 'Cancelling a variable denominator can change the domain.'),
    ('equiv_07', r'\frac{x+1}{2} ≤ 3', '(x+1)/2 ≤ 3', 'no_flag', 'The fraction uses the same expression and nonzero constant denominator.'),
    ('equiv_08', r'\frac{x+1}{2} ≥ 3', '(x+1)/2 ≤ 3', 'flag', 'The comparison reverses direction.'),
    ('equiv_09', r'\frac{x+1}{2} ≤ 3', '0.5*x+0.5 ≤ 3', 'no_flag', 'The constant denominator distributes over the sum.'),
    ('equiv_10', 'f(x+y) ≤ 3', 'f(y+x) ≤ 3', 'no_flag', 'A function receives equivalent additive arguments.'),
    ('equiv_11', 'f(x*y) ≤ 3', 'f(y*x) ≤ 3', 'unmatched', 'Symbolic factor order within the argument is preserved.'),
    ('equiv_12', r'\frac{x}{x} = 1', '1 = 1', 'unmatched', 'No cancellation of a potentially zero denominator.'),
    ('equiv_13', '2(x+1) ≤ 4', '2*x+2 ≤ 4', 'unrecognized', 'Implicit multiplication of a parenthesized expression is not parsed.'),
    ('equiv_14', 'x**0 ≤ 1', '1 ≤ 1', 'unmatched', 'A symbolic zero power is not simplified without domain assumptions.'),
]


def main():
    if OUT.exists(): raise FileExistsError(f'Refusing to overwrite {OUT}')
    data = json.loads(OLD.read_text(encoding='utf-8'))
    updates = {'fraction_06': ('flag', 'One half and zero are different targets.'),
               'arith_05': ('no_flag', 'Addition can be reordered.')}
    for case in data['cases']:
        if case['id'] in updates:
            case['expected'], case['rationale'] = updates[case['id']]
    template = next(c for c in data['cases'] if c['id'] == 'src_limit_01')
    for id, claim in [('source_compound_01', 'h→(1+1)/4'),
                      ('source_compound_02', r'\lim_{h\to\frac{1+1}{4}}')]:
        case = dict(template); case.update(id=id, claim=claim, expected='flag',
                                            rationale='The derivative definition takes h to zero, not one half.')
        data['cases'].append(case)
    for id, claim, passage, expected, note in ADDITIONS:
        data['cases'].append({'id': id, 'claim': claim, 'passage': passage, 'expected': expected,
                              'rationale': note, 'origin': 'synthetic',
                              'passage_sha256': hashlib.sha256(passage.encode('utf-8')).hexdigest()})
    data.update(id='math_guard_development_v6', parent_dataset_sha256=hashlib.sha256(OLD.read_bytes()).hexdigest(),
                description='Version 5 updated and expanded with compound limits, nested fractions and bounded equivalences.')
    OUT.write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(f'Created {OUT} with {len(data["cases"])} cases')


if __name__ == '__main__': main()
