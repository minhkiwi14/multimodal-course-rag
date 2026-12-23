"""Add original prose claims to the versioned math-guard development set."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OLD = ROOT / 'evaluation/math_guard_development_v1.json'
SOURCE = ROOT / 'evaluation/claim_pairs_development_v3.json'
OUT = ROOT / 'evaluation/math_guard_development_v2.json'


def main():
    if OUT.exists(): raise FileExistsError(f'Refusing to overwrite {OUT}')
    data = json.loads(OLD.read_text(encoding='utf-8'))
    sources = json.loads(SOURCE.read_text(encoding='utf-8'))
    by_id = {c['id']: c for c in sources['cases']}
    templates = {c['id']: c for c in data['cases']}
    additions = [('prose_bound_supported', 'bigo_s', 'src_bound_01', 'no_flag'),
                 ('prose_bound_unsupported', 'bigo_u', 'src_bound_01', 'flag'),
                 ('prose_limit_supported', 'calculus_s', 'src_limit_01', 'no_flag'),
                 ('prose_limit_unsupported', 'calculus_u', 'src_limit_01', 'flag')]
    for id, origin, template, expected in additions:
        case = dict(templates[template]); case.update(id=id, claim=by_id[origin]['claim'], expected=expected,
                                                      rationale='Original reviewed development claim with natural-language context.',
                                                      origin_claim_id=origin)
        data['cases'].append(case)
    data.update(id='math_guard_development_v2', parent_dataset_sha256=hashlib.sha256(OLD.read_bytes()).hexdigest(),
                description='Version 1 plus four original prose claims to check parsing in context.')
    OUT.write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(f'Created {OUT} with {len(data["cases"])} cases')


if __name__ == '__main__': main()
