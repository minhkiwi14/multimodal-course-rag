"""Add negated and inconsistent assumption cases to the math development set."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OLD = ROOT / 'evaluation/math_guard_development_v7.json'
OUT = ROOT / 'evaluation/math_guard_development_v8.json'
ADDITIONS = [
    ('domain_negated_01', 'not for nonzero scalar x, x/x ≤ 1', 'for nonzero scalar x, 1 ≤ 1', 'unmatched', 'A negated qualifier is not a nonzero assumption.'),
    ('domain_negated_02', 'for nonzero scalar x, x/x ≤ 1', 'not for nonzero scalar x, 1 ≤ 1', 'unmatched', 'A negated source qualifier is not an assumption.'),
    ('domain_conflict_01', 'for nonzero scalar x, x/x ≤ 1', 'for nonzero scalar x, x=0 and 1 ≤ 1', 'unmatched', 'An explicit zero equality conflicts with the nonzero qualifier.'),
]


def main():
    if OUT.exists(): raise FileExistsError(f'Refusing to overwrite {OUT}')
    data = json.loads(OLD.read_text(encoding='utf-8'))
    for id, claim, passage, expected, note in ADDITIONS:
        data['cases'].append({'id': id, 'claim': claim, 'passage': passage, 'expected': expected,
                              'rationale': note, 'origin': 'synthetic',
                              'passage_sha256': hashlib.sha256(passage.encode('utf-8')).hexdigest()})
    data.update(id='math_guard_development_v8', parent_dataset_sha256=hashlib.sha256(OLD.read_bytes()).hexdigest(),
                description='Version 7 plus negated and inconsistent domain-condition cases.')
    OUT.write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(f'Created {OUT} with {len(data["cases"])} cases')


if __name__ == '__main__': main()
