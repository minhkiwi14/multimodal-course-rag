"""Compare actual independent top-k retrieval runs; optionally generate answers for review."""
import argparse
import json
import sys
import time
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path

from fastembed import TextEmbedding
from qdrant_client import QdrantClient
from ask_materials import CACHE, COLLECTION, INDEX, MODEL, answer_from_sources, check_index
from evaluate_courses import DATASET, known_rank, write_review
from experiment_big_o import installed_models
from index_chunks import ROOT, sha256_file, write_json
from observability import TraceSession
from progress import Progress
from retrieval_strategy import search
from paths import resolve_code_file


def metrics(records, k):
    ranks = [r['known_evidence_rank'] for r in records]
    n = len(ranks)
    return {'questions': n, 'known_evidence_hit_at_k': sum(r is not None and r <= k for r in ranks)/n if n else None,
            'known_evidence_mrr_at_k': sum(1/r for r in ranks if r is not None and r <= k)/n if n else None}


def main():
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, 'reconfigure'):
            stream.reconfigure(encoding='utf-8', errors='replace')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, default=DATASET, help='development set JSON')
    parser.add_argument('--k', nargs='+', type=int, default=[1, 3, 5, 10])
    parser.add_argument('--answers', action='store_true', help='generate and verify each answer; can take a long time')
    parser.add_argument('--model', default='qwen2.5:7b')
    parser.add_argument('--verifier-model', default='qwen2.5:7b')
    parser.add_argument('--trace', action='store_true')
    parser.add_argument('--trace-content', action='store_true')
    args = parser.parse_args()
    if not args.k or len(set(args.k)) != len(args.k) or any(k < 1 or k > 10 for k in args.k):
        parser.error('Use distinct k values between 1 and 10')
    dataset_path = args.dataset.resolve()
    if dataset_path == (ROOT / 'evaluation' / 'heldout_v1').resolve() or (ROOT / 'evaluation' / 'heldout_v1').resolve() in dataset_path.parents:
        parser.error('This development evaluator does not accept the frozen held-out set')
    dataset = json.loads(dataset_path.read_text(encoding='utf-8'))
    cases = dataset['cases']
    if not cases or len({case['id'] for case in cases}) != len(cases):
        raise ValueError('Evaluation cases must have unique IDs')
    folder = ROOT / 'experiments' / 'top_k' / datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
    folder.mkdir(parents=True, exist_ok=False)
    output = folder / 'results.json'
    files = ['evaluate_top_k.py', 'retrieval_strategy.py', 'ask_materials.py', 'citation_verifier.py', 'evidence_selection.py', 'grounding_checks.py', 'condition_coverage.py', 'alignment_guards.py', 'citation_utils.py', 'index_chunks.py', 'observability.py']
    result = {'dataset_id': dataset['id'], 'dataset_sha256': sha256_file(dataset_path), 'index_manifest_sha256': sha256_file(INDEX/'manifest.json'),
              'code_sha256': {f: sha256_file(resolve_code_file(f)) for f in files}, 'k_values': args.k, 'mode': 'course', 'answers_enabled': args.answers,
              'model': args.model if args.answers else None, 'verifier_model': args.verifier_model if args.answers else None,
              'status': 'running', 'runs': []}
    write_json(output, result)
    try:
        with TraceSession(enabled=args.trace or args.trace_content, capture_content=args.trace_content, output_dir=folder/'traces'), Progress('top-k evaluation') as progress:
            progress.update('Loading embedding model and checking index')
            if args.answers:
                installed = installed_models()
                for name in {args.model, args.verifier_model}:
                    if name not in installed:
                        raise RuntimeError('Local model not installed: ' + name)
                result['model_digests'] = {name: installed[name] for name in {args.model, args.verifier_model}}
            embedding = TextEmbedding(model_name=MODEL, cache_dir=str(CACHE), threads=4, local_files_only=True)
            checkpoint = check_index(INDEX, embedding)
            with closing(QdrantClient(path=str(INDEX/'qdrant'))) as client:
                if client.count(COLLECTION, exact=True).count != checkpoint['processed']:
                    raise RuntimeError('Index count does not match its checkpoint')
                for k in args.k:
                    run = {'k': k, 'cases': []}; result['runs'].append(run)
                    for i, case in enumerate(cases, 1):
                        progress.update(f'k={k}: retrieving {i}/{len(cases)} ({case["id"]})')
                        started = time.perf_counter()
                        hits = search(client, embedding, case['question'], case['course'], k)
                        record = {'case': case, 'hits': hits, 'known_evidence_rank': known_rank(hits, case['evidence']), 'retrieval_seconds': round(time.perf_counter()-started, 3)}
                        run['cases'].append(record)
                        write_json(output, result)
                    run['retrieval_metrics'] = metrics(run['cases'], k)
                    write_json(output, result)
            if args.answers:
                for run in result['runs']:
                    for i, record in enumerate(run['cases'], 1):
                        progress.update(f'k={run["k"]}: answering {i}/{len(cases)} ({record["case"]["id"]})')
                        start = time.perf_counter()
                        try:
                            if not record['hits']:
                                raise ValueError('No passages retrieved')
                            trace = []; record['answer_trace'] = trace
                            record.update(answer_from_sources(record['case']['question'], record['hits'], args.model, args.verifier_model, progress, trace=trace))
                        except Exception as error:
                            record.update(answer_kind='error', answer_error=f'{type(error).__name__}: {error}')
                        record['answer_seconds'] = round(time.perf_counter()-start, 3)
                        write_json(output, result)
                    write_review(folder/f'answer_review_k{run["k"]}.csv', run['cases'])
            result['status'] = 'complete'
    except (Exception, KeyboardInterrupt) as error:
        result.update(status='failed', error=f'{type(error).__name__}: {error}')
        write_json(output, result)
        raise
    write_json(output, result)
    print('Results:', output)
    for run in result['runs']:
        print(f'k={run["k"]}: {json.dumps(run["retrieval_metrics"])}')
    if args.answers:
        print('Score answer_review_k*.csv separately after checking the answer and citations.')


if __name__ == '__main__':
    main()
