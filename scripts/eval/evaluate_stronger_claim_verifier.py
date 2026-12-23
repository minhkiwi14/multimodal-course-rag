"""Compare small and larger local NLI gates on the same development claims."""
import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import onnxruntime as ort
from tokenizers import Tokenizer

from citation_verifier import verify_individual
from claim_evidence_selection import selected_span_retry
from evaluate_claim_nli import DEFAULT, MODEL, infer
from evaluate_guarded_nli import metrics
from experiment_big_o import installed_models
from focused_citation_review import focused_retry
from guarded_nli_verifier import combine_reviews
from index_chunks import ROOT, sha256_file, write_json
from progress import Progress
from symbolic_claim_guards import guard_selected_span
from paths import resolve_code_file

LARGER_MODEL = ROOT / 'models/nli_deberta_v3_base'


def load_model(path):
    manifest = json.loads((path / 'manifest.json').read_text(encoding='utf-8'))
    for name, info in manifest['files'].items():
        if sha256_file(path / name) != info['sha256']: raise ValueError('Model hash mismatch: ' + name)
    config = json.loads((path / 'config.json').read_text(encoding='utf-8'))
    if set(config['id2label'].values()) != {'entailment', 'contradiction', 'neutral'}:
        raise ValueError('Unexpected model label mapping')
    tokenizer = Tokenizer.from_file(str(path / 'tokenizer.json'))
    session = ort.InferenceSession(str(path / 'onnx/model_quint8_avx2.onnx'), providers=['CPUExecutionProvider'])
    return manifest, config, tokenizer, session


def compare_gate(answer, small, large, review):
    """Reuse the same citation review when either model predicts entailment."""
    return {'small_gate': combine_reviews(answer, small, review if small['nli_label'] == 'entailment' else None),
            'larger_gate': combine_reviews(answer, large, review if large['nli_label'] == 'entailment' else None)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, default=DEFAULT); parser.add_argument('--model', default='qwen2.5:7b')
    parser.add_argument('--focused-review', action='store_true', help='Compare an experimental focused evidence retry')
    parser.add_argument('--span-review', action='store_true', help='Compare an experimental exact-span evidence retry')
    args = parser.parse_args(); dataset = args.dataset.resolve()
    data = json.loads(dataset.read_text(encoding='utf-8')); cases = data['cases']
    if len({c['id'] for c in cases}) != len(cases): raise ValueError('Duplicate claim IDs')
    models = installed_models()
    if args.model not in models: raise ValueError('Citation reviewer not installed: ' + args.model)
    folder = ROOT / 'experiments/claim_pairs_stronger' / datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
    folder.mkdir(parents=True, exist_ok=False); output = folder / 'results.json'
    code = ['evaluate_stronger_claim_verifier.py', 'evaluate_claim_nli.py', 'evaluate_guarded_nli.py',
            'guarded_nli_verifier.py', 'focused_citation_review.py', 'claim_evidence_selection.py', 'symbolic_claim_guards.py', 'safe_math_expressions.py', 'claim_verifier_consensus.py', 'citation_verifier.py', 'citation_utils.py', 'grounding_checks.py', 'evidence_selection.py', 'retrieval_strategy.py']
    result = {'dataset_id': data['id'], 'dataset_path': str(dataset), 'dataset_sha256': sha256_file(dataset),
              'citation_model': args.model, 'citation_model_digest': models[args.model],
              'code_sha256': {f: sha256_file(resolve_code_file(f)) for f in code},
              'decision_rule': 'For each NLI model, contradiction -> unsupported, neutral -> unclear, entailment requires a complete valid Qwen citation review; both gates share one review per claim.',
              'focused_review_enabled': args.focused_review, 'span_review_enabled': args.span_review, 'status': 'running', 'cases': []}
    write_json(output, result)
    try:
        with Progress('stronger verifier evaluation') as progress:
            progress.update('Loading the two local NLI models')
            small_manifest, small_cfg, small_token, small_session = load_model(MODEL)
            base_manifest, base_cfg, base_token, base_session = load_model(LARGER_MODEL)
            result['small_nli_model'] = small_manifest; result['larger_nli_model'] = base_manifest
            write_json(output, result)
            for i, case in enumerate(cases, 1):
                progress.update(f'Checking {i}/{len(cases)}: {case["id"]}')
                start = time.perf_counter()
                record = {'id': case['id'], 'gold': case['gold'], 'source_path': case['source']['relative_path'],
                          'unit_number': case['source']['unit_number'], 'source_text_sha256': case['source']['text_sha256']}
                outputs = {}
                for name, session, tokenizer, cfg in [('small', small_session, small_token, small_cfg), ('larger', base_session, base_token, base_cfg)]:
                    try:
                        outputs[name] = infer(session, tokenizer, case['source']['text'], case['claim'], cfg['id2label'], cfg['max_position_embeddings'])
                    except Exception as error:
                        outputs[name] = {'verdict': 'error', 'error': f'{type(error).__name__}: {error}'}
                record['small_nli'] = outputs['small']; record['larger_nli'] = outputs['larger']
                review = None; review_error = None
                if any(out.get('nli_label') == 'entailment' for out in outputs.values()):
                    progress.update(f'Checking {i}/{len(cases)}: {case["id"]} with {args.model}')
                    try:
                        review = verify_individual(case['claim'], [case['source']], args.model, use_gpu=True)
                    except Exception as error:
                        review_error = f'{type(error).__name__}: {error}'
                record['shared_citation_review'] = review; record['citation_review_error'] = review_error
                for name, output_name in [('small', 'small_gate'), ('larger', 'larger_gate')]:
                    prediction = outputs[name]
                    if prediction.get('verdict') == 'error':
                        record[output_name] = {'verdict': 'error', 'operational_accept': False, 'error': prediction['error']}
                    elif prediction['nli_label'] == 'entailment' and review_error:
                        record[output_name] = {'verdict': 'error', 'operational_accept': False, 'error': review_error}
                    else:
                        record[output_name] = combine_reviews(case['claim'], prediction, review if prediction['nli_label'] == 'entailment' else None)
                if args.focused_review:
                    try:
                        check = lambda premise, claim: infer(base_session, base_token, premise, claim, base_cfg['id2label'], base_cfg['max_position_embeddings'])
                        progress.update(f'Checking {i}/{len(cases)}: {case["id"]} with focused review')
                        record['larger_focused_gate'] = focused_retry(case['claim'], case['source'], outputs['larger'], record['larger_gate'], check, args.model, use_gpu=True)
                    except Exception as error:
                        record['larger_focused_gate'] = dict(record['larger_gate'], focused_error=f'{type(error).__name__}: {error}')
                if args.span_review:
                    try:
                        check = lambda premise, claim: infer(base_session, base_token, premise, claim, base_cfg['id2label'], base_cfg['max_position_embeddings'])
                        progress.update(f'Checking {i}/{len(cases)}: {case["id"]} with exact-span review')
                        record['larger_span_unchecked'] = selected_span_retry(case['claim'], case['source'], outputs['larger'], record['larger_gate'], check, args.model, use_gpu=True)
                        record['larger_span_gate'] = guard_selected_span(case['claim'], record['larger_span_unchecked'], case['source']['text'])
                    except Exception as error:
                        record['larger_span_unchecked'] = dict(record['larger_gate'], span_error=f'{type(error).__name__}: {error}')
                        record['larger_span_gate'] = dict(record['larger_gate'], span_error=f'{type(error).__name__}: {error}')
                record['seconds'] = round(time.perf_counter() - start, 3)
                result['cases'].append(record); write_json(output, result)
            result['summary'] = {key: metrics(result['cases'], key) for key in ['small_gate', 'larger_gate']}
            if args.focused_review: result['summary']['larger_focused_gate'] = metrics(result['cases'], 'larger_focused_gate')
            if args.span_review:
                result['summary']['larger_span_unchecked'] = metrics(result['cases'], 'larger_span_unchecked')
                result['summary']['larger_span_gate'] = metrics(result['cases'], 'larger_span_gate')
            result['status'] = 'complete'
    except (Exception, KeyboardInterrupt) as error:
        result.update(status='failed', error=f'{type(error).__name__}: {error}'); write_json(output, result); raise
    write_json(output, result); print('Results:', output); print(json.dumps(result['summary'], indent=2))


if __name__ == '__main__':
    main()
