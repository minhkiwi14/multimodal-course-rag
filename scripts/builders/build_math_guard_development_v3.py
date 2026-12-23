"""Version the math-check set with composite-expression abstention cases."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OLD = ROOT / 'evaluation/math_guard_development_v2.json'
OUT = ROOT / 'evaluation/math_guard_development_v3.json'


def main():
    if OUT.exists(): raise FileExistsError(f'Refusing to overwrite {OUT}')
    data = json.loads(OLD.read_text(encoding='utf-8'))
    for i, claim in enumerate(['x ≤ 3+1', 'x+y ≤ 3', '(x-y) ≥ 0', 'T(n) = O(f(n))'], 1):
        passage = 'x ≤ 4'
        data['cases'].append({'id': f'composite_{i:02}', 'claim': claim, 'passage': passage,
                              'expected': 'unrecognized', 'origin': 'synthetic',
                              'rationale': 'Do not treat part of a compound expression as the entire comparison.',
                              'passage_sha256': hashlib.sha256(passage.encode('utf-8')).hexdigest()})
    data.update(id='math_guard_development_v3', parent_dataset_sha256=hashlib.sha256(OLD.read_bytes()).hexdigest(),
                description='Version 2 plus four composite expressions that must not be partially parsed.')
    OUT.write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(f'Created {OUT} with {len(data["cases"])} cases')


if __name__ == '__main__': main()
