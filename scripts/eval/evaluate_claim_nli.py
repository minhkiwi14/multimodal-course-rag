"""Evaluate a local ONNX entailment model on labeled development claims."""
import argparse
import json
import re
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

from index_chunks import ROOT, sha256_file, write_json
from progress import Progress

MODEL = ROOT / 'models/nli_deberta_v3_small'
DEFAULT = ROOT / 'evaluation/claim_pairs_additional_development_v1.json'


def summarize(records):
    result = {'total': len(records), 'correct': 0, 'supported_total': 0, 'unsupported_total': 0,
              'false_support': 0, 'false_reject': 0, 'errors': 0, 'neutral': 0, 'contradiction': 0}
    for r in records:
        gold, prediction = r['gold'], r['verdict']
        result[gold + '_total'] += 1
        if prediction == 'error': result['errors'] += 1
        if prediction == gold: result['correct'] += 1
        if gold == 'unsupported' and prediction == 'supported': result['false_support'] += 1
        if gold == 'supported' and prediction == 'unsupported': result['false_reject'] += 1
        if r.get('nli_label') in ('neutral', 'contradiction'): result[r['nli_label']] += 1
    result['accuracy_counting_errors_as_incorrect'] = result['correct'] / result['total'] if result['total'] else None
    return result


def infer(session, tokenizer, premise, claim, labels, maximum):
    hypothesis = re.sub(r'\[\s*\d+(?:\s*,\s*\d+)*\s*\]', '', claim).strip()
    encoding = tokenizer.encode(premise, hypothesis)
    size = len(encoding.ids)
    if size > maximum:
        raise ValueError(f'Input has {size} tokens; exceeds model limit {maximum}; no truncation performed')
    inputs = {'input_ids': np.asarray([encoding.ids], dtype=np.int64),
              'attention_mask': np.asarray([encoding.attention_mask], dtype=np.int64)}
    logits = session.run(None, inputs)[0][0].astype(np.float64)
    exp = np.exp(logits - np.max(logits)); scores = exp / exp.sum()
    nli_label = labels[str(int(np.argmax(scores)))]
    return {'verdict': 'supported' if nli_label == 'entailment' else 'unsupported', 'nli_label': nli_label,
            'scores': {labels[str(i)]: float(score) for i, score in enumerate(scores)}, 'input_tokens': size}


def main():
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument('--dataset', type=Path, default=DEFAULT); args = parser.parse_args()
    dataset_path = args.dataset.resolve(); data = json.loads(dataset_path.read_text(encoding='utf-8'))
    if len({c['id'] for c in data['cases']}) != len(data['cases']): raise ValueError('Duplicate claim IDs')
    manifest = json.loads((MODEL / 'manifest.json').read_text(encoding='utf-8'))
    for name, info in manifest['files'].items():
        if sha256_file(MODEL / name) != info['sha256']: raise ValueError('Model file hash mismatch: ' + name)
    config = json.loads((MODEL / 'config.json').read_text(encoding='utf-8'))
    labels = config['id2label']
    if set(labels.values()) != {'entailment', 'contradiction', 'neutral'}: raise ValueError('Unexpected model labels')
    folder = ROOT / 'experiments/claim_pairs_nli' / datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
    folder.mkdir(parents=True, exist_ok=False); output = folder / 'results.json'
    result = {'dataset_id': data['id'], 'dataset_path': str(dataset_path), 'dataset_sha256': sha256_file(dataset_path),
              'model': manifest, 'backend': 'ONNX Runtime CPUExecutionProvider', 'code_sha256': sha256_file(Path(__file__)),
              'decision_rule': 'argmax entailment -> supported; argmax neutral or contradiction -> unsupported',
              'status': 'running', 'cases': []}
    write_json(output, result)
    try:
        with Progress('NLI evaluation') as progress:
            progress.update('Loading local NLI model')
            tokenizer = Tokenizer.from_file(str(MODEL / 'tokenizer.json'))
            session = ort.InferenceSession(str(MODEL / 'onnx/model_quint8_avx2.onnx'), providers=['CPUExecutionProvider'])
            for i, case in enumerate(data['cases'], 1):
                progress.update(f'Checking {i}/{len(data["cases"])}: {case["id"]}')
                start = time.perf_counter(); record = {'id': case['id'], 'gold': case['gold'], 'source_path': case['source']['relative_path'],
                                                      'unit_number': case['source']['unit_number'], 'source_text_sha256': case['source']['text_sha256']}
                try:
                    record.update(infer(session, tokenizer, case['source']['text'], case['claim'], labels, config['max_position_embeddings']))
                except Exception as error:
                    record.update(verdict='error', error=f'{type(error).__name__}: {error}')
                record['seconds'] = round(time.perf_counter() - start, 3); result['cases'].append(record); write_json(output, result)
            result['summary'] = summarize(result['cases']); result['status'] = 'complete'
    except (Exception, KeyboardInterrupt) as error:
        result.update(status='failed', error=f'{type(error).__name__}: {error}'); write_json(output, result); raise
    write_json(output, result); print('Results:', output); print(json.dumps(result['summary'], indent=2))


if __name__ == '__main__':
    main()
