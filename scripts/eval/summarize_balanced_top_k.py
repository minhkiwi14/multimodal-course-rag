"""Summarize balanced top-k outcomes and trace latency by actual run order."""
import argparse
import hashlib
import json
import statistics
from collections import Counter, defaultdict
from pathlib import Path

STAGES = ('retrieval', 'query_embedding', 'vector_search', 'definition_evidence', 'ode_form_evidence',
          'limit_context_sources', 'focus_sources', 'local_chat', 'verify_and_repair',
          'verify_individual', 'question_alignment', 'formal_definition_check', 'ode_form_check', 'answer_from_sources')

def summarize(folder):
    data=json.loads((folder/'results.json').read_text(encoding='utf-8'))
    traces=list((folder/'traces').glob('*.json'))
    trace=json.loads((traces[0] if len(traces)==1 else folder/'trace_checkpoint.json').read_text(encoding='utf-8'))
    spans=trace['spans']; children=defaultdict(list)
    for s in spans: children[s['parent_span_id']].append(s)
    roots=[s for s in spans if s['name']=='evaluation_case' and s['parent_span_id'] is None]
    if len(roots)!=len(data['records']): raise ValueError('Trace and saved records do not match')
    def descendants(node):
        out=[]; queue=list(children[node['span_id']])
        while queue:
            s=queue.pop();out.append(s);queue.extend(children[s['span_id']])
        return out
    grouped=defaultdict(list)
    for record, root in zip(data['records'],roots):
        expected=hashlib.sha256(record['case']['question'].encode()).hexdigest()
        if root['input']['k']!=record['k'] or root['input']['question']['sha256']!=expected: raise ValueError('Wrong case order in trace')
        found=defaultdict(list)
        for s in descendants(root):found[s['name']].append(s)
        item={'id':record['case']['id'],'k':record['k'],'position':record['position'],'sequence':record['sequence'],
              'kind':record['answer_kind'],'case_ms':root['duration_ms'],'retrieval_seconds':record['retrieval_seconds'],'answer_seconds':record['answer_seconds']}
        for name in STAGES:
            item[name+'_ms']=sum(s['duration_ms'] for s in found[name]);item[name+'_calls']=len(found[name])
        ttfts=[s['metrics']['ttft_ms'] for s in sorted(found['local_chat'], key=lambda x: x.get('started_at_utc','')) if isinstance(s.get('metrics',{}).get('ttft_ms'),(int,float))]
        item['first_ttft_ms']=ttfts[0] if ttfts else None
        grouped[record['k']].append(item)
    out={'status':data['status'],'trace_status':trace['status'], 'note':'Parent/child spans overlap. Zero durations mean no stage call, not a zero-cost call.', 'setup':[], 'by_k':{}}
    for node in spans:
        if node['name'] in ('evaluation_setup','load_query_embedding_model','check_index','index_count_check'):
            out['setup'].append({'stage':node['name'],'duration_ms':node['duration_ms'],'status':node['status']})
    for k,items in grouped.items():
        metrics={}
        for field in ('case_ms','retrieval_seconds','answer_seconds') + tuple(name+'_ms' for name in STAGES):
            vals=[c[field] for c in items];metrics[field]={'mean':statistics.mean(vals),'median':statistics.median(vals),'min':min(vals),'max':max(vals)}
        ttft_vals=[c['first_ttft_ms'] for c in items if c['first_ttft_ms'] is not None]
        if ttft_vals:
            metrics['first_ttft_ms']={'count':len(ttft_vals),'mean':statistics.mean(ttft_vals),'median':statistics.median(ttft_vals),'min':min(ttft_vals),'max':max(ttft_vals)}
        calls={name:sum(c[name+'_calls'] for c in items) for name in STAGES}
        out['by_k'][str(k)]={'count':len(items),'positions':dict(Counter(c['position'] for c in items)), 'kinds':dict(Counter(c['kind'] for c in items)), 'metrics':metrics,'calls':calls,'cases':items}
    return out

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('folder',type=Path);args=parser.parse_args()
    result=summarize(args.folder);path=args.folder/'stage_latency_summary.json';path.write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8');print('Stage latency:',path)
