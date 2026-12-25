"""Import Colab query vectors and evaluate only dev BM25/dense/RRF methods."""
from __future__ import annotations
import argparse,csv,hashlib,io,json,statistics,time,zipfile
from pathlib import Path
import sys
import faiss,numpy as np,yaml
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path: sys.path.insert(0,str(ROOT))
from src.retrieval.bm25_hybrid import BM25Index,rrf_fuse

MODELS={"multilingual_e5_small":384,"multilingual_e5_base":768,"bge_m3":1024}
def sha(b:bytes)->str:return hashlib.sha256(b).hexdigest()
def metrics(ranked,expected,grades):
    exp=set(expected);out={};first=next((i for i,x in enumerate(ranked,1) if x in exp),None);out['mrr']=1/first if first else 0.0
    for k in (1,3,5,10):
        top=ranked[:k];hits=sum(x in exp for x in top);out[f'recall@{k}']=hits/len(exp) if exp else 0.;out[f'precision@{k}']=hits/k;out[f'hit_rate@{k}']=float(hits>0)
    for k in (3,5,10):
        dcg=sum((2**grades.get(x,0)-1)/np.log2(i+2) for i,x in enumerate(ranked[:k]));ideal=sorted(grades.values(),reverse=True)[:k];idcg=sum((2**r-1)/np.log2(i+2) for i,r in enumerate(ideal));out[f'ndcg@{k}']=dcg/idcg if idcg else 0.
    return out
def run(bundle:Path,root:Path=ROOT):
    with zipfile.ZipFile(bundle) as z:
        names=set(z.namelist());need={'questions.jsonl','benchmark_output_manifest.json'}|{f'{m}.npy' for m in MODELS}
        if names!=need:raise ValueError('Unexpected ZIP entries')
        data={n:z.read(n) for n in names}
    manifest=json.loads(data['benchmark_output_manifest.json']);qs=[json.loads(x) for x in data['questions.jsonl'].decode().splitlines() if x]
    if manifest['mode']!='exploratory_dev' or len(qs)!=36 or any(q['split']!='dev' for q in qs):raise ValueError('Dev-only mode violation')
    if sum(bool(q['answerable']) for q in qs)!=30 or sum(not bool(q['answerable']) for q in qs)!=6:raise ValueError('Expected exactly 30 answerable and 6 out-of-scope dev questions')
    if manifest.get('input_bundle_sha256') != sha((root/'artifacts/colab/exploratory_dev_query_bundle.zip').read_bytes()):raise ValueError('Input bundle mismatch')
    for n,info in manifest['files'].items():
        if sha(data[n])!=info['sha256']:raise ValueError(f'SHA mismatch {n}')
    emb=root/'artifacts/versions/embeddings_v1.1.0_candidate';idxdir=root/'artifacts/versions/indexes_v1.1.0_candidate';im=json.loads((idxdir/'faiss_index_manifest.json').read_text(encoding='utf8'))
    judgments=[json.loads(x) for x in (root/'data/evaluation/relevance_judgments.jsonl').read_text(encoding='utf8').splitlines() if x]
    judgments_by_q={}
    for j in judgments:
        if j['split']=='dev':judgments_by_q.setdefault(j['question_id'],{})[j['article_id']]=int(j['relevance_grade'])
    for q in qs:
        expected=set(q['expected_article_ids'])
        if q['answerable']:
            observed=set(judgments_by_q.get(q['question_id'],{}))
            if not expected or observed!=expected:raise ValueError(f"Missing or mismatched relevance judgments for {q['question_id']}")
            if q['relevance_grades']!={aid:judgments_by_q[q['question_id']][aid] for aid in expected}:raise ValueError(f"Question/judgment grade mismatch for {q['question_id']}")
        elif expected or judgments_by_q.get(q['question_id']):raise ValueError(f"Out-of-scope question has relevance judgments: {q['question_id']}")
    chunks=[json.loads(x) for x in (emb/'canonical_chunks.jsonl').read_text(encoding='utf8').splitlines() if x];mapping=[json.loads(x) for x in (idxdir/'index_row_mapping.jsonl').read_text(encoding='utf8').splitlines() if x]
    if len(chunks)!=1999 or len(mapping)!=1999:raise ValueError('Candidate artifacts mismatch')
    bm=BM25Index(chunks);records=[];latency={}
    vectors={m:np.load(io.BytesIO(data[f'{m}.npy']),allow_pickle=False) for m in MODELS}
    for m,d in MODELS.items():
        if manifest['models'][m]['dimension']!=d or vectors[m].shape!=(36,d) or vectors[m].dtype!=np.float32 or not np.isfinite(vectors[m]).all():raise ValueError(f'Bad matrix {m}')
        if not np.allclose(np.linalg.norm(vectors[m].astype(np.float64),axis=1),1,atol=1e-5):raise ValueError(f'Bad norms {m}')
    latency_parts={}
    for qidx,q in enumerate(qs):
        t=time.perf_counter();bh=bm.search(q['question'],top_k=1999);tb=(time.perf_counter()-t)*1000
        rankings={'M1_BM25':[x.parent_article_id for x in bh]};times={'M1_BM25':(tb,0.,0.)}
        for m,d in MODELS.items():
            key={'multilingual_e5_small':'M2_E5S','multilingual_e5_base':'M3_E5B','bge_m3':'M4_BGE'}[m];ix=faiss.read_index(str(idxdir/f'{m}.faiss'));t=time.perf_counter();scores,positions=ix.search(vectors[m][qidx:qidx+1],ix.ntotal);td=(time.perf_counter()-t)*1000;rr=[];seen=set()
            for pos in positions[0]:
                aid=mapping[int(pos)]['parent_article_id']
                if aid not in seen:seen.add(aid);rr.append(aid)
            rankings[key]=rr;times[key]=(0.,td,0.)
            for k in (10,30,60):
                hk=f'M5_RRF_E5S_k{k}' if m=='multilingual_e5_small' else f'M6_RRF_E5B_k{k}' if m=='multilingual_e5_base' else f'M7_RRF_BGE_k{k}'
                t=time.perf_counter();fused=rrf_fuse([rankings['M1_BM25'],rr],k=k,top_k=1999);tf=(time.perf_counter()-t)*1000;rankings[hk]=[x.parent_article_id for x in fused];times[hk]=(0.,0.,tf)
            latency.setdefault(key,[]).append(td)
            for k in (10,30,60):
                hk=f'M5_RRF_E5S_k{k}' if m=='multilingual_e5_small' else f'M6_RRF_E5B_k{k}' if m=='multilingual_e5_base' else f'M7_RRF_BGE_k{k}'
                latency.setdefault(hk,[]).append(times[hk][2])
                latency_parts.setdefault(hk,{'dense_search_ms':[],'bm25_search_ms':[],'fusion_ms':[],'hybrid_total_ms':[]})
                latency_parts[hk]['dense_search_ms'].append(td);latency_parts[hk]['bm25_search_ms'].append(tb);latency_parts[hk]['fusion_ms'].append(times[hk][2]);latency_parts[hk]['hybrid_total_ms'].append(tb+td+times[hk][2])
        for method,rank in rankings.items():
            if method=='M1_BM25':latency.setdefault(method,[]).append(tb)
            if q['answerable']:
                for met,val in metrics(rank,q['expected_article_ids'],q['relevance_grades']).items():records.append({'question_id':q['question_id'],'domain':q['legal_domain'],'question_type':q['question_type'],'answerable':True,'method':method,'metric':met,'value':val,'split':'dev'})
            else:records.append({'question_id':q['question_id'],'domain':q['legal_domain'],'question_type':q['question_type'],'answerable':False,'method':method,'metric':'top1_candidate','value':rank[0] if rank else '', 'split':'dev'})
    out=root/'reports/retrieval/exploratory_dev_results';out.mkdir(exist_ok=True)
    with (out/'per_question.csv').open('w',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=records[0].keys());w.writeheader();w.writerows(records)
    metric_rows=[r for r in records if r['answerable'] and r['metric']!='top1_candidate']
    if not metric_rows:raise ValueError('No retrieval metrics were calculated; expected judgments and positive dev questions are required')
    methods={}
    grouped={}
    for row in metric_rows:grouped.setdefault((row['method'],row['metric']),[]).append(float(row['value']))
    for (method,metric),vals in grouped.items():methods.setdefault(method,{})[metric]={'mean':statistics.mean(vals),'n':len(vals)}
    if len(methods)!=13:raise ValueError(f'Expected metrics for 13 configurations, calculated {len(methods)}')
    summary={'mode':'exploratory_dev','test_questions_included':0,'test_metrics_computed':False,'answerable_dev_questions':30,'out_of_scope_dev_questions':6,'judged_positive_questions':sum(q['answerable'] for q in qs),'methods':methods,'latency_ms':{},'latency_components_ms':{}}
    for method,vals in latency.items():summary['latency_ms'][method]={'mean':statistics.mean(vals),'median':statistics.median(vals),'p95':float(np.percentile(vals,95))}
    for method,parts in latency_parts.items():summary['latency_components_ms'][method]={name:{'mean':statistics.mean(vals),'median':statistics.median(vals),'p95':float(np.percentile(vals,95))} for name,vals in parts.items()}
    for method in ('M1_BM25','M2_E5S','M3_E5B','M4_BGE'):
        vals=latency[method];summary['latency_components_ms'][method]={'search_ms':{'mean':statistics.mean(vals),'median':statistics.median(vals),'p95':float(np.percentile(vals,95))}}
    (out/'aggregate_metrics.csv').write_text('method,metric,n,mean\n'+'\n'.join(f'{method},{metric},{value["n"]},{value["mean"]}' for method,metrics_by_name in methods.items() for metric,value in metrics_by_name.items())+'\n',encoding='utf8')
    (out/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf8')
    return summary
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('bundle',type=Path);a=p.parse_args();print(json.dumps(run(a.bundle),indent=2))
