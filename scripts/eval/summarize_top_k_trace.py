"""Summarize per-k stage timings from a completed top-k evaluation trace."""
import argparse
import hashlib
import json
import statistics
from collections import defaultdict
from pathlib import Path


def summarize(folder):
    data = json.loads((folder / 'results.json').read_text(encoding='utf-8'))
    if data['status'] != 'complete': raise ValueError('Evaluation is not complete')
    traces = list((folder / 'traces').glob('*.json'))
    if len(traces) != 1: raise ValueError('Expected one complete evaluation trace')
    trace = json.loads(traces[0].read_text(encoding='utf-8'))
    spans = trace['spans']; children = defaultdict(list)
    for span in spans: children[span['parent_span_id']].append(span)
    retrieval = [s for s in spans if s['parent_span_id'] is None and s['name'] == 'retrieval']
    answers = [s for s in spans if s['parent_span_id'] is None and s['name'] == 'answer_from_sources']
    records = [(run['k'], case) for run in data['runs'] for case in run['cases']]
    if len(retrieval) != len(records) or len(answers) != len(records): raise ValueError('Trace does not contain one retrieval and answer root per record')
    def descendants(root):
        result=[]; stack=list(children[root['span_id']])
        while stack:
            item=stack.pop();result.append(item);stack.extend(children[item['span_id']])
        return result
    def question_hash(span):
        value=span['input']['question']
        return value.get('sha256') if isinstance(value,dict) else hashlib.sha256(value.encode('utf-8')).hexdigest()
    grouped=defaultdict(list)
    for (k, case), search, answer in zip(records,retrieval,answers):
        expected=hashlib.sha256(case['case']['question'].encode('utf-8')).hexdigest()
        if question_hash(search)!=expected or question_hash(answer)!=expected or search['input']['limit'] != k: raise ValueError('Trace ordering or question does not match results')
        descendants_by_name=defaultdict(list)
        for span in descendants(search)+descendants(answer): descendants_by_name[span['name']].append(span)
        item={'id':case['case']['id'], 'kind':case['answer_kind'], 'retrieval_seconds':case['retrieval_seconds'], 'answer_seconds':case['answer_seconds'],
              'retrieval_span_ms':search['duration_ms'], 'answer_span_ms':answer['duration_ms']}
        for name in ('query_embedding','vector_search','local_chat','verify_and_repair','verify_individual','question_alignment','formal_definition_check','ode_form_check'):
            values=descendants_by_name[name];item[name+'_ms']=round(sum(s['duration_ms'] for s in values),3);item[name+'_calls']=len(values)
        grouped[k].append(item)
    out={'trace_file':str(traces[0]),'note':'Span times overlap: local_chat may occur within verify_and_repair; verify_individual and question_alignment are also inside it. Zero means no recorded calls. Retrieval setup and evidence-selection time are not separately traced.', 'by_k':{}}
    for k, items in grouped.items():
        metrics={}
        for field in ('retrieval_seconds','answer_seconds','query_embedding_ms','vector_search_ms','local_chat_ms','verify_and_repair_ms','verify_individual_ms','question_alignment_ms','formal_definition_check_ms','ode_form_check_ms'):
            values=[x[field] for x in items]; metrics[field]={'mean':statistics.mean(values),'median':statistics.median(values),'min':min(values),'max':max(values)}
        out['by_k'][str(k)]={'count':len(items),'metrics':metrics,'cases':items}
    return out

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('folder',type=Path);args=parser.parse_args()
    report=summarize(args.folder);path=args.folder/'stage_latency_summary.json';path.write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8');print('Stage latency summary:',path)
