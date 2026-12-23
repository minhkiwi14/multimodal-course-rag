"""Resume unfinished answers from a recorded development evaluation into a new file."""
import argparse
import json
import sys
import time
from pathlib import Path
from ask_materials import INDEX, answer_from_sources
from evaluate_courses import write_review
from experiment_big_o import installed_models
from index_chunks import ROOT, sha256_file, write_json
from progress import Progress
from paths import resolve_code_file


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint', type=Path)
    args = parser.parse_args()
    path = args.checkpoint.resolve()
    allowed = (ROOT / 'experiments' / 'top_k').resolve()
    if allowed not in path.parents:
        parser.error('checkpoint must be a development top-k run')
    result = json.loads(path.read_text(encoding='utf-8'))
    if result.get('status') != 'running' or not result.get('answers_enabled'):
        parser.error('checkpoint must be an interrupted running answer evaluation')
    for name, digest in result['code_sha256'].items():
        if sha256_file(resolve_code_file(name)) != digest:
            raise RuntimeError('Code changed since checkpoint: ' + name)
    if sha256_file(INDEX / 'manifest.json') != result['index_manifest_sha256']:
        raise RuntimeError('Index manifest changed since checkpoint')
    installed = installed_models()
    for name, digest in result['model_digests'].items():
        if installed.get(name) != digest:
            raise RuntimeError('Model changed or unavailable: ' + name)
    output = path.parent / 'resumed_results.json'
    if output.exists():
        raise FileExistsError(output)
    result['resume'] = {'checkpoint': str(path), 'checkpoint_sha256': sha256_file(path),
                        'python_version': sys.version, 'note': 'Only unfinished answers rerun after environment restart; retrieval and completed answers from original checkpoint.'}
    write_json(output, result)
    try:
        with Progress('resume development') as progress:
            for run in result['runs']:
                pending = [x for x in run['cases'] if 'answer_kind' not in x]
                for i, record in enumerate(pending, 1):
                    progress.update(f"Answering pending {i}/{len(pending)}: {record['case']['id']}")
                    start = time.perf_counter()
                    trace = []
                    record['answer_trace'] = trace
                    try:
                        if not record['hits']:
                            raise ValueError('No passages retrieved')
                        record.update(answer_from_sources(record['case']['question'], record['hits'], result['model'], result['verifier_model'], progress, trace=trace))
                    except Exception as error:
                        record.update(answer_kind='error', answer_error=f'{type(error).__name__}: {error}')
                    record['answer_seconds'] = round(time.perf_counter()-start, 3)
                    write_json(output, result)
                write_review(path.parent / f'resumed_answer_review_k{run["k"]}.csv', run['cases'])
            result['status'] = 'complete'
    except (Exception, KeyboardInterrupt) as error:
        result['status'] = 'failed'
        result['error'] = f'{type(error).__name__}: {error}'
        write_json(output, result)
        raise
    write_json(output, result)
    print('Resumed results:', output)


if __name__ == '__main__':
    main()
