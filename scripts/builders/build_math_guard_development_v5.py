"""Add partial-coverage and parser-budget cases to the math development set."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OLD = ROOT / 'evaluation/math_guard_development_v4.json'
OUT = ROOT / 'evaluation/math_guard_development_v5.json'
ADDITIONS = [
    ('partial_01', 'x≤2 and x+y≥3', 'x≤2 and x+y≤3', 'partial', 'One comparison is parsed; the unhandled second comparison is not silently treated as checked.'),
    ('partial_02', 'x≤2 and f(g(x))≤h(x)', 'x≤2 and f(g(x))≤h(x)', 'partial', 'A second nested comparison is not silently ignored when a simple comparison was parsed.'),
    ('budget_01', 'x≤2**100', 'x≤4', 'unrecognized', 'The exponent exceeds the bounded parser limit.'),
]


def main():
    if OUT.exists(): raise FileExistsError(f'Refusing to overwrite {OUT}')
    data = json.loads(OLD.read_text(encoding='utf-8'))
    for id, claim, passage, expected, note in ADDITIONS:
        data['cases'].append({'id': id, 'claim': claim, 'passage': passage, 'expected': expected,
                              'rationale': note, 'origin': 'synthetic',
                              'passage_sha256': hashlib.sha256(passage.encode('utf-8')).hexdigest()})
    data.update(id='math_guard_development_v5', parent_dataset_sha256=hashlib.sha256(OLD.read_bytes()).hexdigest(),
                description='Version 4 plus partial-coverage and parser-limit cases.')
    OUT.write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(f'Created {OUT} with {len(data["cases"])} cases')


if __name__ == '__main__': main()
