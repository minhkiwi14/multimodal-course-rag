"""Balanced development-only top-k evaluation with per-case latency traces."""
import argparse
import hashlib
import json
import sys
import time
from collections import Counter
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path

from qdrant_client import QdrantClient
from ask_materials import INDEX, COLLECTION, answer_from_sources, check_index, checked_collection_count, load_query_embedding_model
from evaluate_courses import DATASET, evidence_key, known_rank, write_review
from evaluate_top_k import metrics
from experiment_big_o import installed_models
from index_chunks import ROOT, sha256_file, write_json
from guardrails import GuardrailAuditLog, check_input_guardrails, check_retrieval_guardrails
from observability import TraceSession, traced
from progress import Progress
from retrieval_strategy import search
from paths import resolve_code_file


def balanced_orders(values, count):
    """Rotate k positions across cases; each k occupies each position equally when divisible."""
    return [values[i % len(values):] + values[:i % len(values)] for i in range(count)]


def case_recall_at_k(hits, evidence):
    """Fraction of labeled ground-truth evidence pages recovered in the top-k hits."""
    if not evidence:
        return None
    expected = {evidence_key(item) for item in evidence}
    found = {evidence_key(hit) for hit in hits}
    return round(len(expected & found) / len(expected), 4)


def compute_retrieval_metrics(records, k):
    """Compute Hit@k, Recall@k, MRR@k over answerable cases, plus guardrail abstention rate on OOD/blocked cases."""
    answerable = [r for r in records if (r.get('case') or {}).get('evidence')]
    base = metrics(answerable, k)
    recalls = [r['recall_at_k'] for r in answerable if r.get('recall_at_k') is not None]
    base['recall_at_k'] = round(sum(recalls) / len(recalls), 4) if recalls else None
    non_answerable = [r for r in records if not (r.get('case') or {}).get('evidence')]
    if non_answerable:
        blocked = sum(1 for r in non_answerable if r.get('answer_kind') in {'input_blocked', 'policy_refusal', 'low_relevance_abstention', 'identifier_abstention'})
        base['non_answerable_cases'] = len(non_answerable)
        base['non_answerable_caught_rate'] = round(blocked / len(non_answerable), 4)
    return base


@traced('evaluation_case')
def evaluate_case(client, embedding, case_id, question, course, evidence, k, model, verifier, progress, audit=None, auto_route=True, hybrid_rerank=True, retrieve_only=False):
    input_gate = check_input_guardrails(question, audit=audit)
    if not input_gate['allowed']:
        return {
            'hits': [],
            'known_evidence_rank': None,
            'recall_at_k': None,
            'retrieval_seconds': 0.0,
            'route_info': {},
            'answer_kind': input_gate['answer_kind'],
            'answer': input_gate['answer'],
            'warnings': input_gate['warnings'],
            'answer_seconds': 0.0,
        }
    safe_question = input_gate['question']
    started = time.perf_counter()
    route_info = {}
    hits = search(client, embedding, safe_question, course, k, auto_route=auto_route, hybrid_rerank=hybrid_rerank, route_info=route_info)
    retrieval = round(time.perf_counter() - started, 3)
    record = {
        'hits': hits,
        'known_evidence_rank': known_rank(hits, evidence) if evidence else None,
        'recall_at_k': case_recall_at_k(hits, evidence),
        'retrieval_seconds': retrieval,
        'route_info': route_info,
    }
    if retrieve_only:
        gate = check_retrieval_guardrails(safe_question, hits, audit=audit, route_info=route_info)
        record['answer_kind'] = 'retrieved_only' if gate['allowed'] else gate['answer_kind']
        record['warnings'] = input_gate['warnings'] + gate['warnings']
        record['answer_seconds'] = 0.0
        return record
    started = time.perf_counter()
    try:
        if not hits: raise ValueError('No passages retrieved')
        record['answer_trace'] = []
        record.update(answer_from_sources(safe_question, hits, model, verifier, progress, trace=record['answer_trace'], stream_tokens=True, audit=audit, route_info=route_info))
    except Exception as error:
        record.update(answer_kind='error', answer_error=f'{type(error).__name__}: {error}')
    record['answer_seconds'] = round(time.perf_counter() - started, 3)
    return record


@traced('evaluation_setup')
def setup_model():
    embedding = load_query_embedding_model()
    return embedding, check_index(INDEX, embedding)


def main():
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, 'reconfigure'): stream.reconfigure(encoding='utf-8', errors='replace')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, default=DATASET)
    parser.add_argument('--k', nargs='+', type=int, default=[3, 5, 10])
    parser.add_argument('--model', default='qwen2.5:7b')
    parser.add_argument('--verifier-model', default='qwen2.5:7b')
    parser.add_argument('--mode', choices=('course', 'unfiltered'), default='course')
    parser.add_argument('--no-auto-route', action='store_true')
    parser.add_argument('--no-hybrid-rerank', action='store_true')
    parser.add_argument('--retrieve-only', action='store_true', help='evaluate retrieval + guardrails without LLM generation (fast)')
    parser.add_argument('--resume', type=Path, default=None, help='resume an interrupted experiment folder from its saved results.json')
    args = parser.parse_args()
    if len(args.k) < 2 or len(set(args.k)) != len(args.k) or any(k < 1 or k > 10 for k in args.k): parser.error('Use at least two distinct k values between 1 and 10')
    dataset_path = args.dataset.resolve(); forbidden = (ROOT / 'evaluation' / 'heldout_v1').resolve()
    if dataset_path == forbidden or forbidden in dataset_path.parents: parser.error('Held-out data is not accepted')
    dataset = json.loads(dataset_path.read_text(encoding='utf-8')); cases = dataset['cases']
    if not cases or len({c['id'] for c in cases}) != len(cases): raise ValueError('Evaluation cases must have unique IDs')
    files = ['evaluate_balanced_top_k.py','evaluate_top_k.py','retrieval_strategy.py','course_routing.py','ask_materials.py','citation_verifier.py','evidence_selection.py','guardrails.py','grounding_checks.py','condition_coverage.py','alignment_guards.py','symbolic_claim_guards.py','citation_utils.py','index_chunks.py','observability.py']
    if args.resume is not None:
        folder = args.resume.resolve()
        output = folder / 'results.json'
        if not output.is_file():
            parser.error(f'Cannot resume: {output} does not exist')
        result = json.loads(output.read_text(encoding='utf-8'))
        result['status'] = 'running'
        result.pop('error', None)
    else:
        folder = ROOT / 'experiments' / 'top_k_balanced' / datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
        folder.mkdir(parents=True, exist_ok=False); output = folder / 'results.json'
        result = {'dataset_id':dataset['id'], 'dataset_sha256':sha256_file(dataset_path), 'index_manifest_sha256':sha256_file(INDEX/'manifest.json'),
                  'code_sha256':{f:sha256_file(resolve_code_file(f)) for f in files},'k_values':args.k, 'mode':args.mode,
                  'auto_route':not args.no_auto_route, 'hybrid_rerank':not args.no_hybrid_rerank, 'schedule':'cyclic rotation by question',
                  'model':args.model,'verifier_model':args.verifier_model,'status':'running','records':[]}
    done_keys = {(r['case']['id'], r['k']) for r in result.get('records', [])}
    write_json(output,result)
    try:
        audit = GuardrailAuditLog(log_file=folder / 'guardrails.jsonl', persist=True, capture_content=False)
        with TraceSession(enabled=True, output_dir=folder/'traces') as tracing, Progress('balanced top-k') as progress:
            progress.update('Checking model and loading the query embedding model')
            if not args.retrieve_only:
                installed=installed_models()
                for name in {args.model,args.verifier_model}:
                    if name not in installed: raise RuntimeError('Local model not installed: '+name)
                result['model_digests']={name:installed[name] for name in {args.model,args.verifier_model}}
            embedding,checkpoint=setup_model()
            with closing(QdrantClient(path=str(INDEX/'qdrant'))) as client:
                if checked_collection_count(client) != checkpoint['processed']: raise RuntimeError('Index count does not match its checkpoint')
                for i,(case,order) in enumerate(zip(cases,balanced_orders(args.k,len(cases))),1):
                    for position,k in enumerate(order,1):
                        if (case['id'], k) in done_keys:
                            continue
                        progress.update(f'Question {i}/{len(cases)}, position {position}/{len(order)}, k={k}: {case["id"]}')
                        query_course = case['course'] if args.mode == 'course' else None
                        value=evaluate_case(client,embedding,case['id'],case['question'],query_course,case['evidence'],k,args.model,args.verifier_model,progress,audit=audit,auto_route=not args.no_auto_route,hybrid_rerank=not args.no_hybrid_rerank,retrieve_only=args.retrieve_only)
                        result['records'].append({'case':case,'k':k,'position':position,'sequence':len(result['records'])+1,**value})
                        if not args.retrieve_only or len(result['records']) % 15 == 0:
                            write_json(output,result);tracing.checkpoint(folder/'trace_checkpoint.json')
                        progress.update(f'Completed {len(result["records"])}/{len(cases)*len(args.k)}: k={k}, {case["id"]}, {value["answer_kind"]}')
            for k in args.k:
                rows=[r for r in result['records'] if r['k']==k]
                write_review(folder/f'answer_review_k{k}.csv',rows)
            result['retrieval_metrics']={str(k):compute_retrieval_metrics([r for r in result['records'] if r['k']==k],k) for k in args.k}
            result['status']='complete';write_json(output,result);tracing.checkpoint(folder/'trace_checkpoint.json')
    except (Exception,KeyboardInterrupt) as error:
        result.update(status='failed',error=f'{type(error).__name__}: {error}');write_json(output,result);raise
    print('Balanced results:',output)
    print('Retrieval:',json.dumps(result['retrieval_metrics'],indent=2))


if __name__=='__main__': main()
