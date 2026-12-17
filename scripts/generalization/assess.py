"""Compare complete, sealed outputs. Holdout gold is only read inside project_score."""
from collections import defaultdict, Counter
from pathlib import Path
from statistics import mean
import random

from study import (OLD, OUT, REPORT, SPLIT, SOURCE, SOURCE_HASH, ROOT, LABELS, INVALID,
                   PARTS, HERE, blind_id, digest, encoded, gate, index, lines, metrics, publish, read, save,
                   sha, subset, transfer)


def answers(path):
    data=path/'answers.jsonl'
    seal=read(path/'seal.json')
    if sha(data.read_bytes())!=seal['sha256']:
        raise ValueError('Changed predictions')
    rows=index(lines(data))
    if len(rows)!=seal['n'] or any(set(r)!={'id','predicted_label'} for r in rows.values()):
        raise ValueError('Invalid sealed answers')
    return {k:r['predicted_label'] for k,r in rows.items()}


def seal(path,pred,keys):
    if not pred or set(pred)!=set(keys) or not set(pred.values())<=set(LABELS)|{INVALID}:
        raise ValueError('Invalid coverage or label')
    save(path/'answers.jsonl',({'id':k,'predicted_label':pred[k]} for k in sorted(pred)))
    publish(path/'seal.json',encoded({'n':len(pred),'sha256':sha((path/'answers.jsonl').read_bytes())}))


def independent(y,p):
    # Independent TP/FP/FN implementation; invalid is a false negative for the gold class.
    if set(y)!=set(p):
        raise ValueError('Incomplete')
    hits=Counter(v for k,v in y.items() if p[k]==v)
    actual,called=Counter(y.values()),Counter(p.values())
    return sum(hits.values())/len(y),mean(2*hits[v]/(actual[v]+called[v]) for v in LABELS if actual[v])


def audited(y,p,keys):
    keys=set(keys)
    result=subset(y,p,keys)
    acc,f=independent({k:y[k] for k in keys},{k:p[k] for k in keys})
    if abs(acc-result['accuracy'])>1e-12 or abs(f-result['macro_f1'])>1e-12:
        raise ValueError('Independent audit failed')
    return result


def intervals(y,p,metadata,n=2000):
    import numpy as np
    by=defaultdict(lambda:defaultdict(list))
    for k in y:
        by[metadata[k]['source']][metadata[k]['group']].append(k)
    rng=np.random.default_rng(42)
    total=np.zeros((n,3,4),dtype=np.int64)
    yy=list(LABELS)
    for s in sorted(by):
        cells=np.zeros((len(by[s]),3,4),dtype=np.int64)
        for j,g in enumerate(sorted(by[s])):
            for k in by[s][g]:
                cells[j,yy.index(y[k]),(yy+[INVALID]).index(p[k])]+=1
        draws=rng.integers(len(cells),size=(n,len(cells)))
        total+=cells[draws].sum(axis=1)
    tp=total.diagonal(axis1=1,axis2=2)
    acc=tp.sum(axis=1)/total.sum(axis=(1,2))
    den=total.sum(axis=2)+total.sum(axis=1)[:,:3]
    f=np.divide(2*tp,den,out=np.zeros_like(tp,dtype=float),where=den>0).mean(axis=1)
    return {k:np.quantile(v,[.025,.975]).tolist() for k,v in [('accuracy',acc),('macro_f1',f)]}


def project_score(folder):
    pred=answers(folder)
    if sha(SOURCE.read_bytes())!=SOURCE_HASH or sha(SPLIT.read_bytes())!=read(REPORT/'baseline.json')['inputs']['split']:
        raise ValueError('Wrong evaluation data')
    part=read(SPLIT)['partition']
    y,meta={},{}
    for r in lines(SOURCE):
        k=blind_id(r['id'])
        y[k]=r['label']
        meta[k]={'source':r['id'][:3],'group':digest(r.get('source_title') or r['group']),
                 'part':part[r['id']]}
    if len(y)!=4407 or set(y)!=set(pred) or Counter(x['part'] for x in meta.values())!=PARTS:
        raise ValueError('Project panel mismatch')
    hold=[k for k,r in meta.items() if r['part'].startswith('confirm')]
    baseline={r['id']:r['predicted_label'] for r in lines(OLD/'predictions.jsonl')}
    report={}
    for name,keys in [('overall',list(y)),('holdout',hold)]:
        m=audited(y,pred,keys)
        m['intervals']=intervals({k:y[k] for k in keys},pred,meta)
        m['improved']=sum(pred[k]==y[k]!=baseline[k] for k in keys)
        m['harmed']=sum(baseline[k]==y[k]!=pred[k] for k in keys)
        report[name]=m
    for src in ('r2a','r2b'):
        report[src]=audited(y,pred,[k for k in meta if meta[k]['source']==src])
    report['pass']=gate(report['overall']) and gate(report['holdout'])
    return report


def external_score(name,base_dir,candidate_dir):
    preds=[answers(folder) for folder in (base_dir,candidate_dir)]
    panel=OUT/'panels'/name
    manifest=read(REPORT/'external.json')['batches'][name]
    if sha((panel/'gold.jsonl').read_bytes())!=manifest['gold']:
        raise ValueError('Changed answers')
    meta=index(lines(panel/'gold.jsonl'))
    y={k:r['label'] for k,r in meta.items()}
    def one(p):
        if set(p)!=set(y):
            raise ValueError('Wrong panel')
        report={s:audited(y,p,[k for k,r in meta.items() if r['source']==s])
                for s in ('anli','proofwriter')}
        report['overall']=audited(y,p,y)
        report['intervals']=intervals(y,p,meta)
        return report
    base,method=map(one,preds)
    return {'base':base,'candidate':method,'transfer':transfer(base,method)}


def public_baseline():
    # Historical 27B single reasoning already ran on these public development rows.
    data={}
    for sub,prefix,run in [('public_panel','dev_','full'),('long_public','','long')]:
        inp=ROOT/'outputs/general_nli'/sub/(prefix+'input.jsonl')
        folder=ROOT/'outputs/general_nli/27b'/('ordinary-think-'+run)
        labels=index(lines(folder/'predictions.jsonl'))
        for row in lines(inp):
            key=digest(row['evidence']+'\0'+row['claim'])[:24]
            data[key]=labels[row['id']]['predicted_label']
    return data


def combine(primary,second,method):
    if set(primary)!=set(second):
        raise ValueError('Unpaired readings')
    unknown='NOT ENOUGH INFO'
    def label(a,b):
        if a==INVALID:
            return b
        if b==INVALID or a==b:
            return a
        if method=='fallback':
            return a
        if method=='veto':
            return unknown if b==unknown else a
        if method=='check':
            return unknown if a!=b else a
        if method=='review':
            return b if a!=unknown else a
        raise ValueError('Unknown decision rule')
    return {k:label(v,second[k]) for k,v in primary.items()}


def compare(name,tag):
    gold=index(lines(OUT/'panels'/name/'gold.jsonl'))
    y={k:r['label'] for k,r in gold.items()}
    if name=='public':
        baseline=public_baseline()
    elif name in ('dev','train','pilot'):
        baseline={r['id']:r['predicted_label'] for r in lines(OLD/'predictions.jsonl') if r['id'] in gold}
    else:
        raise ValueError('Development panels only')
    second=answers(OUT/'runs'/name/tag)
    scores={}
    for method in ('original','second','fallback','veto','check','review'):
        p=baseline if method=='original' else second if method=='second' else combine(baseline,second,method)
        m=metrics(y,p)
        by={src:audited(y,p,[k for k,g in gold.items() if g['source']==src])
            for src in sorted({g['source'] for g in gold.values()})}
        scores[method]={'overall':m,**by}
        print(name,method,m['correct'],round(m['macro_f1'],4),
              {k:round(v['macro_f1'],4) for k,v in by.items()})
    publish(REPORT/'dev'/name/(tag+'-pairs.json'),encoded(scores))


if __name__=='__main__':
    import sys
    compare(*sys.argv[1:])
