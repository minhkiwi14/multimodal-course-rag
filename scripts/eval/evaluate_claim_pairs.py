"""Measure claim verification against a reviewed development set, without held-out data."""
import argparse
import collections
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from citation_verifier import verify_individual, review_issues
from claim_verifier_consensus import verify_consensus
from experiment_big_o import installed_models
from index_chunks import ROOT, sha256_file, write_json
from progress import Progress
from paths import resolve_code_file

DATASET = ROOT / 'evaluation' / 'claim_pairs_development_v1.json'


def summarize(records):
    counts = collections.Counter()
    for item in records:
        gold, prediction = item['gold'], item.get('verdict', 'error')
        counts['total'] += 1; counts['gold_' + gold] += 1; counts['prediction_' + prediction] += 1
        if prediction in ('supported', 'unsupported'):
            counts['classified'] += 1; counts['correct'] += prediction == gold
        if gold == 'unsupported' and prediction == 'supported': counts['false_support'] += 1
        if gold == 'supported' and prediction == 'unsupported': counts['false_reject'] += 1
        if gold == 'unsupported' and item.get('operational_accept'): counts['unsupported_accepted'] += 1
        if gold == 'supported' and not item.get('operational_accept'): counts['supported_not_accepted'] += 1
    n=counts['total']; classified=counts['classified']
    return {'counts': dict(counts), 'classified_accuracy': counts['correct']/classified if classified else None,
            'accuracy_counting_abstentions_and_errors_as_not_correct': counts['correct']/n if n else None,
            'unsupported_false_support_rate': counts['false_support']/counts['gold_unsupported'] if counts['gold_unsupported'] else None,
            'unsupported_operational_accept_rate': counts['unsupported_accepted']/counts['gold_unsupported'] if counts['gold_unsupported'] else None}


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--model',default='qwen2.5:7b')
    parser.add_argument('--dataset', type=Path, default=DATASET)
    parser.add_argument('--strategy', choices=['individual', 'consensus'], default='individual');args=parser.parse_args()
    dataset_path=args.dataset.resolve();dataset=json.loads(dataset_path.read_text(encoding='utf-8'));cases=dataset['cases']
    if len({x['id'] for x in cases}) != len(cases): raise ValueError('Duplicate claim IDs')
    models=installed_models()
    if args.model not in models: raise RuntimeError('Local model not installed: '+args.model)
    folder=ROOT/'experiments'/'claim_pairs'/datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ');folder.mkdir(parents=True,exist_ok=False)
    output=folder/'results.json'; files=['evaluate_claim_pairs.py','claim_verifier_consensus.py','citation_verifier.py','citation_utils.py','retrieval_strategy.py','ask_materials.py','alignment_guards.py','grounding_checks.py']
    result={'dataset_id':dataset['id'],'dataset_path':str(dataset_path),'dataset_sha256':sha256_file(dataset_path),'strategy':args.strategy,'model':args.model,'model_digest':models[args.model],'code_sha256':{f:sha256_file(resolve_code_file(f)) for f in files},'status':'running','cases':[]}
    write_json(output,result)
    try:
        with Progress('claim evaluation') as progress:
            for i,case in enumerate(cases,1):
                progress.update(f'Checking {i}/{len(cases)}: {case["id"]}')
                start=time.perf_counter();record={'id':case['id'],'gold':case['gold'],'source_path':case['source']['relative_path'],'unit_type':case['source']['unit_type'],'unit_number':case['source']['unit_number'],'source_text_sha256':case['source']['text_sha256']}
                try:
                    verifier=verify_consensus if args.strategy == 'consensus' else verify_individual
                    review=verifier(case['claim'],[case['source']],args.model,use_gpu=True,progress=progress)
                    claims=review['claims'];record['review']=review
                    record['verdict']=claims[0]['verdict'] if len(claims)==1 else 'unclear'
                    record['issues']=review_issues(case['claim'],review)
                    record['operational_accept']=not record['issues'] and record['verdict']=='supported'
                except Exception as error:
                    record.update(verdict='error',error=f'{type(error).__name__}: {error}',operational_accept=False)
                record['seconds']=round(time.perf_counter()-start,3);result['cases'].append(record);write_json(output,result)
            result['summary']=summarize(result['cases']);result['status']='complete'
    except (Exception,KeyboardInterrupt) as error:
        result.update(status='failed',error=f'{type(error).__name__}: {error}');write_json(output,result);raise
    write_json(output,result);print('Results:',output);print(json.dumps(result['summary'],indent=2))


if __name__=='__main__':main()
