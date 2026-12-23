"""Version development cases for symbolic targets, products and domain conditions."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OLD = ROOT / 'evaluation/math_guard_development_v6.json'
OUT = ROOT / 'evaluation/math_guard_development_v7.json'
ADDITIONS = [
    ('sym_target_01', 'x→a', 'x→a', 'no_flag', 'Identical symbolic targets.'),
    ('sym_target_02', 'x→a+1', 'x→1+a', 'no_flag', 'The additive target forms are equivalent.'),
    ('sym_target_03', 'x→a+1', 'x→a', 'flag', 'The targets differ by the nonzero constant one.'),
    ('sym_target_04', 'x→a', 'x→b', 'ambiguous', 'Different symbols can still have the same value.'),
    ('sym_target_05', 'x→a+1', 'x→b+1', 'ambiguous', 'The relationship between a and b is unknown.'),
    ('sym_target_06', 'x→a-a', 'x→0', 'no_flag', 'The bounded polynomial target simplifies to zero.'),
    ('sym_target_07', 'x→a-a+1', 'x→0', 'flag', 'The bounded polynomial target simplifies to one.'),
    ('sym_target_08', 'x→1/a', 'x→1/a', 'ambiguous', 'The denominator has no explicit nonzero scalar condition.'),
    ('sym_target_09', 'for nonzero scalar a, x→1/a', 'for nonzero scalar a, x→1/a', 'no_flag', 'Both local contexts provide the denominator condition.'),
    ('sym_target_10', 'for nonzero scalar a, x→1/a', 'x→1/a', 'ambiguous', 'The cited context lacks the condition.'),
    ('implicit_01', '2(x+1) ≤ 4', '2*x+2 ≤ 4', 'no_flag', 'A numeric factor distributes across a group.'),
    ('implicit_02', '2(x+1) ≥ 4', '2*x+2 ≤ 4', 'flag', 'The equivalent expression reverses the bound.'),
    ('implicit_03', '2x ≤ 3', '2*x ≤ 3', 'no_flag', 'A numeric factor is implicit.'),
    ('implicit_04', '(x+1)(x-1) ≤ 4', 'x*x-1 ≤ 4', 'no_flag', 'Grouped products expand without reordering symbolic factors.'),
    ('implicit_05', '2f(x) ≥ 3', '2*f(x) ≤ 3', 'flag', 'The equivalent product reverses the bound.'),
    ('implicit_06', 'x(y+1) ≤ 4', 'x*(y+1) ≤ 4', 'unmatched', 'A name followed by parentheses can be a function call and is not assumed to be multiplication.'),
    ('implicit_07', 'f(x)(x+1) ≤ 4', 'f(x)*(x+1) ≤ 4', 'unrecognized', 'A function result followed by parentheses is ambiguous.'),
    ('domain_01', 'for nonzero scalar x, x/x ≤ 1', 'for nonzero scalar x, 1 ≤ 1', 'no_flag', 'The same local nonzero scalar condition permits x/x to simplify.'),
    ('domain_02', 'for nonzero scalar x, x/x > 1', 'for nonzero scalar x, 1 ≤ 1', 'flag', 'Under the shared condition the strict comparison is not established.'),
    ('domain_03', 'x/x ≤ 1', 'for nonzero scalar x, 1 ≤ 1', 'unmatched', 'The unconditional claim does not carry the source condition.'),
    ('domain_04', 'for nonzero scalar x, x/x ≤ 1', '1 ≤ 1', 'unmatched', 'The cited source does not carry the condition.'),
    ('domain_05', 'for nonzero scalar x, x^0 ≤ 1', 'for nonzero scalar x, 1 ≤ 1', 'no_flag', 'The explicit nonzero scalar condition permits the zero-power identity.'),
    ('domain_06', 'x^0 ≤ 1', '1 ≤ 1', 'unmatched', 'The zero-power identity is not assumed at zero.'),
    ('domain_07', 'for nonzero scalar x, y/y ≤ 1', 'for nonzero scalar x, 1 ≤ 1', 'unmatched', 'A condition on x does not establish a condition on y.'),
    ('domain_08', 'for nonzero scalar x, (x+1)/(x+1) ≤ 1', 'for nonzero scalar x, 1 ≤ 1', 'unmatched', 'Nonzero x does not establish that x+1 is nonzero.'),
    ('domain_09', 'for real scalar x ≠ 0, x/x ≤ 1', 'where real scalar x ≠ 0, 1 ≤ 1', 'no_flag', 'An explicit nonzero real scalar qualifier appears in both contexts.'),
    ('domain_10', 'x/x ≤ 1', 'Assume x ≠ 0. 1 ≤ 1', 'unmatched', 'The claim is unqualified and the source does not explicitly specify a scalar.'),
]


def main():
    if OUT.exists(): raise FileExistsError(f'Refusing to overwrite {OUT}')
    data = json.loads(OLD.read_text(encoding='utf-8'))
    updates = {'target_08': ('ambiguous', 'The symbolic denominator lacks an explicit nonzero scalar condition.'),
               'equiv_13': ('no_flag', 'A numeric coefficient before a group is recognized as multiplication.')}
    for case in data['cases']:
        if case['id'] in updates: case['expected'], case['rationale'] = updates[case['id']]
    for id, claim, passage, expected, note in ADDITIONS:
        data['cases'].append({'id': id, 'claim': claim, 'passage': passage, 'expected': expected,
                              'rationale': note, 'origin': 'synthetic',
                              'passage_sha256': hashlib.sha256(passage.encode('utf-8')).hexdigest()})
    data.update(id='math_guard_development_v7', parent_dataset_sha256=hashlib.sha256(OLD.read_bytes()).hexdigest(),
                description='Version 6 updated and expanded with symbolic targets, implicit multiplication and scoped domain cases.')
    OUT.write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(f'Created {OUT} with {len(data["cases"])} cases')


if __name__ == '__main__': main()
