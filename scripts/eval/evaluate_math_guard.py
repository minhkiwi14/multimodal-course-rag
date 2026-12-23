"""Compare explicit mathematical mismatch checks on a development set."""
import argparse
import hashlib
import importlib.util
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from symbolic_claim_guards import inspect_symbolic_claim
from paths import resolve_code_file

ROOT = Path(__file__).resolve().parents[2]
DEFAULT = ROOT / 'evaluation/math_guard_development_v1.json'
BASELINE = ROOT / 'evaluation/baselines/symbolic_claim_guards_v6.py'


def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()


def outcome(inspection):
    if inspection['issues']: return 'flag'
    if inspection['ambiguous']: return 'ambiguous'
    if inspection['status'] in {'unrecognized', 'unmatched', 'partial'}: return inspection['status']
    return 'no_flag'


def summarize(cases, key):
    result = Counter()
    for case in cases:
        expected, prediction = case['expected'], case[key]['outcome']
        result['total'] += 1; result['expected_' + expected] += 1; result['predicted_' + prediction] += 1
        if expected == 'flag':
            result['mismatches_flagged'] += prediction == 'flag'
            result['mismatches_unflagged'] += prediction != 'flag'
        elif expected == 'no_flag':
            result['compatible_false_flags'] += prediction == 'flag'
            result['compatible_checked_without_flag'] += prediction == 'no_flag'
            result['compatible_not_checked'] += prediction not in {'flag', 'no_flag'}
        else:
            result['flags_on_unresolved_cases'] += prediction == 'flag'
        if prediction != 'coverage_unknown': result['outcome_matches_expected'] += prediction == expected
    return dict(result)


def main():
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument('--dataset', type=Path, default=DEFAULT)
    parser.add_argument('--baseline', type=Path, default=BASELINE); args = parser.parse_args()
    dataset = args.dataset.resolve(); data = json.loads(dataset.read_text(encoding='utf-8')); cases = data['cases']
    if len({c['id'] for c in cases}) != len(cases): raise ValueError('Duplicate case IDs')
    baseline_path = args.baseline.resolve(); spec = importlib.util.spec_from_file_location('legacy_math_guard', baseline_path)
    old = importlib.util.module_from_spec(spec); spec.loader.exec_module(old)
    folder = ROOT / 'experiments/math_guard' / datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
    folder.mkdir(parents=True, exist_ok=False); path = folder / 'results.json'
    results = {'dataset_id': data['id'], 'dataset_sha256': sha(dataset), 'baseline_sha256': sha(baseline_path),
               'candidate_sha256': sha(resolve_code_file('symbolic_claim_guards.py')), 'expression_parser_sha256': sha(resolve_code_file('safe_math_expressions.py')), 'evaluation_sha256': sha(Path(__file__)), 'scoped_rational_sha256': sha(resolve_code_file('scoped_rational_checks.py')),
               'status': 'running', 'cases': []}
    if baseline_path.name == 'symbolic_claim_guards_v3.py':
        results['baseline_expression_parser_sha256'] = sha(baseline_path.with_name('safe_math_expressions_v3.py'))
    if baseline_path.name == 'symbolic_claim_guards_v4.py':
        results['baseline_expression_parser_sha256'] = sha(baseline_path.with_name('safe_math_expressions_v4.py'))
    if baseline_path.name == 'symbolic_claim_guards_v5.py':
        results['baseline_expression_parser_sha256'] = sha(baseline_path.with_name('safe_math_expressions_v5.py'))
    if baseline_path.name == 'symbolic_claim_guards_v6.py':
        results['baseline_expression_parser_sha256'] = sha(baseline_path.with_name('safe_math_expressions_v6.py'))
    if baseline_path.name == 'symbolic_claim_guards_v7.py':
        results['baseline_expression_parser_sha256'] = sha(baseline_path.with_name('safe_math_expressions_v7.py'))
        results['baseline_scoped_rational_sha256'] = sha(baseline_path.with_name('scoped_rational_checks_v7.py'))
    if baseline_path.name == 'symbolic_claim_guards_v8.py':
        results['baseline_expression_parser_sha256'] = sha(baseline_path.with_name('safe_math_expressions_v8.py'))
        results['baseline_scoped_rational_sha256'] = sha(baseline_path.with_name('scoped_rational_checks_v8.py'))
    if baseline_path.name == 'symbolic_claim_guards_v9.py':
        results['baseline_expression_parser_sha256'] = sha(baseline_path.with_name('safe_math_expressions_v9.py'))
        results['baseline_scoped_rational_sha256'] = sha(baseline_path.with_name('scoped_rational_checks_v9.py'))
    if baseline_path.name == 'symbolic_claim_guards_v10.py':
        results['baseline_expression_parser_sha256'] = sha(baseline_path.with_name('safe_math_expressions_v10.py'))
        results['baseline_scoped_rational_sha256'] = sha(baseline_path.with_name('scoped_rational_checks_v10.py'))
    if baseline_path.name == 'symbolic_claim_guards_v11.py':
        results['baseline_expression_parser_sha256'] = sha(baseline_path.with_name('safe_math_expressions_v11.py'))
        results['baseline_scoped_rational_sha256'] = sha(baseline_path.with_name('scoped_rational_checks_v11.py'))
    path.write_text(json.dumps(results, indent=2) + '\n', encoding='utf-8')
    try:
        for i, case in enumerate(cases, 1):
            if i == 1 or i % 10 == 0 or i == len(cases): print(f'Checking {i}/{len(cases)}: {case["id"]}', flush=True)
            legacy_inspection = old.inspect_symbolic_claim(case['claim'], case['passage']) if hasattr(old, 'inspect_symbolic_claim') else None
            legacy_issues = legacy_inspection['issues'] if legacy_inspection is not None else old.symbolic_support_issues(case['claim'], case['passage'])
            inspection = inspect_symbolic_claim(case['claim'], case['passage'])
            old_outcome = outcome(legacy_inspection) if legacy_inspection is not None else ('flag' if legacy_issues else 'coverage_unknown')
            record = {'id': case['id'], 'origin': case['origin'], 'expected': case['expected'],
                      'source_path': case.get('source_path'), 'unit_number': case.get('unit_number'),
                      'passage_sha256': case['passage_sha256'],
                      'baseline': {'outcome': old_outcome, 'issues': legacy_issues, 'inspection': legacy_inspection},
                      'candidate': {'outcome': outcome(inspection), 'inspection': inspection}}
            results['cases'].append(record)
        results['summary'] = {key: summarize(results['cases'], key) for key in ('baseline', 'candidate')}
        results['status'] = 'complete'
    except (Exception, KeyboardInterrupt) as error:
        results.update(status='failed', error=f'{type(error).__name__}: {error}'); raise
    finally:
        path.write_text(json.dumps(results, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    print('Results:', path); print(json.dumps(results['summary'], indent=2))


if __name__ == '__main__': main()
