"""Compare raw NLI with a citation-gated NLI verifier on development pairs."""
import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import onnxruntime as ort
from tokenizers import Tokenizer

from evaluate_claim_nli import MODEL, DEFAULT, infer
from experiment_big_o import installed_models
from guarded_nli_verifier import retry_guarded, verify_guarded
from index_chunks import ROOT, sha256_file, write_json
from progress import Progress
from paths import resolve_code_file


def metrics(cases, key):
    totals = {'total': len(cases), 'supported_total': 0, 'unsupported_total': 0,
              'correct': 0, 'false_support': 0, 'false_reject': 0, 'unclear': 0, 'error': 0,
              'supported_accepted': 0, 'unsupported_accepted': 0}
    for case in cases:
        gold = case['gold']; item = case[key]; prediction = item['verdict']
        totals[gold + '_total'] += 1
        totals['correct'] += prediction == gold
        totals['false_support'] += gold == 'unsupported' and prediction == 'supported'
        totals['false_reject'] += gold == 'supported' and prediction == 'unsupported'
        totals['unclear'] += prediction == 'unclear'
        totals['error'] += prediction == 'error'
        if item.get('operational_accept'):
            totals[gold + '_accepted'] += 1
    totals['accuracy_counting_unclear_and_error_as_incorrect'] = totals['correct'] / totals['total'] if totals['total'] else None
    if key == 'raw_nli':
        del totals['supported_accepted']; del totals['unsupported_accepted']
    return totals


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, default=DEFAULT)
    parser.add_argument('--model', default='qwen2.5:7b')
    parser.add_argument('--retry', action='store_true', help='Compare a quote-checked alternate citation review')
    args = parser.parse_args()
    dataset = args.dataset.resolve(); data = json.loads(dataset.read_text(encoding='utf-8'))
    if len({c['id'] for c in data['cases']}) != len(data['cases']): raise ValueError('Duplicate case IDs')
    manifest = json.loads((MODEL / 'manifest.json').read_text(encoding='utf-8'))
    for name, info in manifest['files'].items():
        if sha256_file(MODEL / name) != info['sha256']: raise ValueError('Model hash mismatch: ' + name)
    config = json.loads((MODEL / 'config.json').read_text(encoding='utf-8'))
    labels = config['id2label']
    if set(labels.values()) != {'entailment', 'contradiction', 'neutral'}: raise ValueError('Unexpected NLI labels')
    models = installed_models()
    if args.model not in models: raise ValueError('Citation reviewer not installed: ' + args.model)
    folder = ROOT / 'experiments/claim_pairs_guarded' / datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
    folder.mkdir(parents=True, exist_ok=False); output = folder / 'results.json'
    code = ['evaluate_guarded_nli.py', 'guarded_nli_verifier.py', 'evaluate_claim_nli.py', 'claim_verifier_consensus.py', 'citation_verifier.py', 'citation_utils.py', 'grounding_checks.py']
    result = {'dataset_id': data['id'], 'dataset_sha256': sha256_file(dataset), 'dataset_path': str(dataset),
              'nli_model': manifest, 'citation_model': args.model, 'citation_model_digest': models[args.model],
              'code_sha256': {f: sha256_file(resolve_code_file(f)) for f in code},
              'decision_rule': 'NLI contradiction -> unsupported; neutral -> unclear; entailment requires a valid, complete citation review or becomes unclear.', 'retry_enabled': args.retry,
              'status': 'running', 'cases': []}
    write_json(output, result)
    try:
        with Progress('guarded NLI evaluation') as progress:
            progress.update('Loading local NLI model')
            tokenizer = Tokenizer.from_file(str(MODEL / 'tokenizer.json'))
            session = ort.InferenceSession(str(MODEL / 'onnx/model_quint8_avx2.onnx'), providers=['CPUExecutionProvider'])
            for i, case in enumerate(data['cases'], 1):
                progress.update(f'Checking {i}/{len(data["cases"])}: {case["id"]}')
                started = time.perf_counter()
                record = {'id': case['id'], 'gold': case['gold'], 'source_path': case['source']['relative_path'],
                          'unit_number': case['source']['unit_number'], 'source_text_sha256': case['source']['text_sha256']}
                try:
                    raw = infer(session, tokenizer, case['source']['text'], case['claim'], labels, config['max_position_embeddings'])
                    record['raw_nli'] = raw
                    try:
                        record['guarded'] = verify_guarded(case['claim'], case['source'], raw, args.model, use_gpu=True, progress=progress)
                    except Exception as error:
                        record['guarded'] = {'verdict': 'error', 'operational_accept': False, 'error': f'{type(error).__name__}: {error}'}
                except Exception as error:
                    record['raw_nli'] = {'verdict': 'error', 'error': f'{type(error).__name__}: {error}'}
                    record['guarded'] = {'verdict': 'error', 'operational_accept': False, 'error': 'NLI failed'}
                if args.retry:
                    try:
                        check = lambda premise, claim: infer(session, tokenizer, premise, claim, labels, config['max_position_embeddings'])
                        record['retried'] = retry_guarded(case['claim'], case['source'], record['guarded'], check, args.model, use_gpu=True, progress=progress)
                    except Exception as error:
                        record['retried'] = dict(record['guarded'], retry_error=f'{type(error).__name__}: {error}')
                record['seconds'] = round(time.perf_counter() - started, 3); result['cases'].append(record); write_json(output, result)
            result['summary'] = {'raw_nli': metrics(result['cases'], 'raw_nli'), 'guarded': metrics(result['cases'], 'guarded')}
            if args.retry: result['summary']['retried'] = metrics(result['cases'], 'retried')
            result['status'] = 'complete'
    except (Exception, KeyboardInterrupt) as error:
        result.update(status='failed', error=f'{type(error).__name__}: {error}'); write_json(output, result); raise
    write_json(output, result); print('Results:', output); print(json.dumps(result['summary'], indent=2))


if __name__ == '__main__':
    main()
