"""Build a versioned claim-development set from saved development passages."""
import copy
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OLD = ROOT / 'evaluation/claim_pairs_development_v1.json'
RUN = ROOT / 'experiments/top_k/20261209T032641_465113Z/results.json'
OUT = ROOT / 'evaluation/claim_pairs_development_v2.json'

NOTES = {
    'logic_s': 'The slide supplies this as the negation of the bus-or-watch statement, not as a real-world report.',
    'logic_u': 'The given negation has neither event; the claim gives a different expression.',
    'cache_s': 'The cache-hit formula joins both conditions with AND.',
    'cache_u': 'The formula requires matching tags as well as a valid bit.',
    'bigo_s': 'The definition gives c > 0, n0 > 0, n > n0, and T(n) ≤ c f(n).',
    'bigo_u': 'An upper bound does not establish the asserted lower bound; equality in a particular case is possible.',
    'network_s': 'TCP service lists reliable transfer, flow control and congestion control.',
    'network_u': 'UDP service lists unreliable transfer and no flow or congestion control.',
    'security_s': 'The slide explicitly associates MAC with integrity and encryption with confidentiality.',
    'security_u': 'The slide describes its SSH example as insecure; its provably secure label belongs to IPSec.',
    'ode_s': 'The stated standard form is y prime + p(t)y = g(t).',
    'ode_u': 'The passage explicitly says some first-order linear equations are not separable.',
    'convolution_s': 'The passage says inputs, kernels and outputs generalize to 2D matrices.',
    'convolution_u': 'The passage says 2D matrices replace 1D vectors.',
    'bleu_s': 'The passage describes BLEU as precision-oriented and corpus-level.',
    'bleu_u': 'The passage says precision-oriented and corpus-level, not recall and a single sentence.',
}

EXTRA = [
    ('calculus', 'y1s1_calculus_01', 'The notes define the derivative at x0 using a limit as h approaches zero. [1].', 'The notes define the derivative at x0 using a limit as h approaches infinity. [1].', 'The displayed definition uses h approaching zero.'),
    ('eigen', 'y1s2_eigen_01', 'The notes require an eigenvector to be nonzero. [1].', 'The notes allow the zero vector to be an eigenvector. [1].', 'The definition specifies a nonzero vector.'),
    ('friction', 'y2s2_physics_01', 'In the brick example, the static friction coefficient is 0.40 and the kinetic friction coefficient is 0.30. [1].', 'In the brick example, the static friction coefficient is 0.30 and the kinetic friction coefficient is 0.40. [1].', 'The example assigns 0.40 to static and 0.30 to kinetic friction.'),
    ('ode_existence', 'y3s1_ode_02', 'The slide asks whether an initial value problem has a solution and whether it is unique. [1].', 'The slide proves that every initial value problem has exactly one solution. [1].', 'The slide poses existence and uniqueness questions; it does not prove a universal theorem.'),
]


def main():
    old = json.loads(OLD.read_text(encoding='utf-8'))
    run = json.loads(RUN.read_text(encoding='utf-8'))['runs'][0]['cases']
    cases = copy.deepcopy(old['cases'])
    for case in cases:
        case['review_note'] = NOTES[case['id']]
        case['label_basis'] = 'assistant-reviewed indexed passage; provisional, not independently reviewed'
        case['origin_case_id'] = case['id']
        if case['id'] == 'logic_s':
            case['claim'] = 'The slide gives the negation of the bus-or-watch statement as: the bus was not late and Tom’s watch was not slow. [1].'
        if case['id'] == 'logic_u':
            case['claim'] = 'The slide gives the negation of the bus-or-watch statement as: the bus was late and Tom’s watch was slow. [1].'
    for name, run_id, supported, unsupported, note in EXTRA:
        entry = next(c for c in run if c['case']['id'] == run_id)
        references = entry['case']['evidence']
        source = copy.deepcopy(next(h for h in entry['hits'] if any(h['relative_path'] == e['path'] and h['unit_number'] == e['unit_number'] and h['unit_type'] == e['unit_type'] for e in references)))
        source['number'] = 1
        source['text_sha256'] = hashlib.sha256(source['text'].encode('utf-8')).hexdigest()
        for suffix, claim, gold in [('s', supported, 'supported'), ('u', unsupported, 'unsupported')]:
            cases.append({'id': name + '_' + suffix, 'course': source['course'], 'claim': claim, 'gold': gold,
                          'source': copy.deepcopy(source), 'review_note': note,
                          'label_basis': 'assistant-reviewed indexed passage; provisional, not independently reviewed',
                          'origin_development_case': run_id})
    if OUT.exists():
        raise FileExistsError(f'Refusing to overwrite versioned set: {OUT}')
    data = {'id': 'claim_pairs_development_v2', 'description': '24 provisional assistant-reviewed claim–passage pairs from saved development retrievals; unsupported means not established by this passage.',
            'parent_dataset_sha256': hashlib.sha256(OLD.read_bytes()).hexdigest(), 'origin_run': str(RUN.relative_to(ROOT)).replace('\\', '/'),
            'review_limitations': 'Single assistant review of extracted passages, not independent human review or original-page verification. Some extraction damages symbols. Matched claims share passages and are not independent.', 'cases': cases}
    OUT.write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(f'Created {OUT}: {len(cases)} claims; {len({c["course"] for c in cases})} courses')


if __name__ == '__main__':
    main()
