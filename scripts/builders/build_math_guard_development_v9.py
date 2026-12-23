"""Version development cases for scoped rational identities."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OLD = ROOT / 'evaluation/math_guard_development_v8.json'
OUT = ROOT / 'evaluation/math_guard_development_v9.json'
ADDITIONS = [
    ('rational_01', 'for real scalar x with x≠1, (x*x-1)/(x-1) ≤ 3', 'for real scalar x with x≠1, x+1 ≤ 3', 'no_flag', 'The excluded root permits exact linear-factor cancellation.'),
    ('rational_02', 'for real scalar x with x≠1, (x*x-1)/(x-1) ≥ 3', 'for real scalar x with x≠1, x+1 ≤ 3', 'flag', 'The equivalent expressions have opposite bound directions.'),
    ('rational_03', 'for real scalar x with x≠1, ((x-1)*(x+1))/(x-1) ≤ 3', 'for real scalar x with x≠1, x+1 ≤ 3', 'no_flag', 'The explicitly factored denominator is nonzero in both contexts.'),
    ('rational_04', 'for real scalar x with x≠1, (x*x-1)/(2*(x-1)) ≤ 3', 'for real scalar x with x≠1, (x+1)/2 ≤ 3', 'no_flag', 'A nonzero constant multiple of the same linear denominator is covered.'),
    ('rational_05', 'for real scalar x with x≠1/2, ((2*x-1)*(x+2))/(2*x-1) ≤ 3', 'for real scalar x with x≠0.5, x+2 ≤ 3', 'no_flag', 'Equivalent fractional exclusions make the denominator nonzero.'),
    ('rational_06', 'for real scalar x with x≠-1, (x*x-1)/(x+1) ≤ 3', 'for real scalar x with x≠-1, x-1 ≤ 3', 'no_flag', 'The excluded negative root permits cancellation.'),
    ('rational_07', '(x*x-1)/(x-1) ≤ 3', 'for real scalar x with x≠1, x+1 ≤ 3', 'unmatched', 'The claim does not carry the source domain.'),
    ('rational_08', 'for real scalar x with x≠1, (x*x-1)/(x-1) ≤ 3', 'x+1 ≤ 3', 'unmatched', 'The cited source does not carry the condition.'),
    ('rational_09', 'for real scalar x with x≠2, (x*x-1)/(x-1) ≤ 3', 'for real scalar x with x≠2, x+1 ≤ 3', 'unmatched', 'Excluding two does not exclude the denominator zero at one.'),
    ('rational_10', 'for real scalar x with x≠1, (x*x-2)/(x-1) ≤ 3', 'for real scalar x with x≠1, x+1 ≤ 3', 'unmatched', 'The numerator is not exactly divisible by the denominator.'),
    ('rational_11', 'for real scalar x with x≠1, (x*y-1)/(x-1) ≤ 3', 'for real scalar x with x≠1, x+1 ≤ 3', 'unmatched', 'The numerator contains an undeclared second variable.'),
    ('rational_12', 'for real scalar x with x≠1, (x*x-1)/(x-1) ≤ 3', 'for real scalar x with x≠1 or x=1, x+1 ≤ 3', 'unmatched', 'A disjunctive qualifier does not guarantee the exclusion.'),
    ('rational_13', 'for real scalar x with x≠1, (x*x-1)/(x-1) ≤ 3', 'for real scalar x with x≠1, x=1 and x+1 ≤ 3', 'unmatched', 'Contradictory source conditions must not be used.'),
    ('rational_14', 'for scalar x with x≠1, (x*x-1)/(x-1) ≤ 3', 'for scalar x with x≠1, x+1 ≤ 3', 'unmatched', 'The restricted rational rule requires an explicit real scalar.'),
    ('rational_15', 'not for real scalar x with x≠1, (x*x-1)/(x-1) ≤ 3', 'for real scalar x with x≠1, x+1 ≤ 3', 'unmatched', 'A negated condition is not an assumption.'),
    ('rational_16', 'for real scalar x with x≠1, (x*x-1)/(x-1) ≤ 3', 'for real scalar x with x≠2, x+1 ≤ 3', 'unmatched', 'Different exclusions are not shared.'),
    ('rational_17', 'for real scalar x with x≠1, (x*x-1)/(x-1) ≤ 3', 'for real scalar x with x≠1\nx+1 ≤ 3', 'unmatched', 'A condition on another line is not treated as locally scoped.'),
    ('rational_18', 'for real scalar x with x≠1, (x*x-1)/(x-1) ≤ 3', 'for real scalar x with x≠1, x+2 ≤ 3', 'unmatched', 'The alleged reduced expression is different.'),
    ('rational_19', 'for real scalar x with x≠0, x/x ≤ 1', 'for real scalar x with x≠0, 1 ≤ 1', 'no_flag', 'The explicit real-scalar zero exclusion permits cancellation.'),
    ('rational_20', 'for real scalar a with a≠1, x→(a*a-1)/(a-1)', 'for real scalar a with a≠1, x→a+1', 'no_flag', 'The symbolic limit targets agree under the shared exclusion.'),
    ('rational_21', 'for real scalar a with a≠1, x→(a*a-1)/(a-1)', 'for real scalar a with a≠1, x→a+2', 'flag', 'The targets differ by a nonzero constant on the shared domain.'),
    ('rational_22', 'x→(a*a-1)/(a-1)', 'x→a+1', 'ambiguous', 'The denominator condition is not established.'),
]


def main():
    if OUT.exists(): raise FileExistsError(f'Refusing to overwrite {OUT}')
    data = json.loads(OLD.read_text(encoding='utf-8'))
    for id, claim, passage, expected, note in ADDITIONS:
        data['cases'].append({'id': id, 'claim': claim, 'passage': passage, 'expected': expected,
                              'rationale': note, 'origin': 'synthetic',
                              'passage_sha256': hashlib.sha256(passage.encode('utf-8')).hexdigest()})
    template = next(c for c in data['cases'] if c['id'] == 'src_limit_01')
    for id, claim in [('source_rational_01', 'for real scalar h with h≠0, h/h ≤ 1'),
                      ('source_rational_02', 'for real scalar h with h≠1, (h*h-1)/(h-1) ≤ 3')]:
        case = dict(template); case.update(id=id, claim=claim, expected='unmatched',
                                           rationale='The derivative excerpt does not state this rational comparison and condition.')
        data['cases'].append(case)
    data.update(id='math_guard_development_v9', parent_dataset_sha256=hashlib.sha256(OLD.read_bytes()).hexdigest(),
                description='Version 8 plus locally scoped rational-identity and domain-condition cases.')
    OUT.write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(f'Created {OUT} with {len(data["cases"])} cases')


if __name__ == '__main__': main()
