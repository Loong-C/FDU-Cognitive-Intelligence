"""Three-stage open-world check. Routing only depends on the primary verdict."""
from study import OUT, REPORT, OLD, INVALID, LABELS, index, lines, metrics, subset, publish, encoded
from assess import answers, public_baseline

NEUTRAL='NOT ENOUGH INFO'
AUX='ground-1-0-none'
VERIFIER='audit-1536-1-none'
RULES={'both':('REFUTES','SUPPORTS'),'refutation':('REFUTES',),'support':('SUPPORTS',)}
BASE=dict(mode='ordinary',budget=3072,thinking=True,fallback='none')
FALLBACK=dict(mode='ground',budget=1,thinking=False,fallback='none')
REVIEW=dict(mode='audit',budget=1536,thinking=True,fallback='none')


def route(base,rule):
    if not set(base.values()) <= set(LABELS)|{INVALID}:
        raise ValueError('Invalid baseline')
    return ({k for k,v in base.items() if v==INVALID},
            {k for k,v in base.items() if v in RULES[rule]})


def apply(base,fallback,review,rule):
    needs,checks=route(base,rule)
    if not needs<=fallback.keys() or not checks<=review.keys():
        raise ValueError('Missing review or recovery stage')
    out=base.copy()
    for k in needs:
        out[k]=fallback[k]
    for k in checks:
        if review[k]==NEUTRAL:
            out[k]=NEUTRAL
    return out


def compare_dev(name,review,ground,base,meta):
    y={k:r['label'] for k,r in meta.items()}
    def score(p):
        m=metrics(y,p)
        improved=sum(p[k]==y[k]!=base[k] for k in y)
        harmed=sum(base[k]==y[k]!=p[k] for k in y)
        by={s:subset(y,p,[k for k in y if meta[k]['source']==s])
            for s in sorted(set(v['source'] for v in meta.values()))}
        return {'overall':m,'improved':improved,'harmed':harmed,**by}
    fallback={k:ground[k] if v==INVALID else v for k,v in base.items()}
    result={'baseline':score(base),'fallback':score(fallback)}
    for rule in RULES:
        p=apply(base,ground,review,rule)
        result[rule]=score(p)
        result[rule]['review_added']=sum(p[k]==y[k]!=fallback[k] for k in y)
        result[rule]['review_lost']=sum(fallback[k]==y[k]!=p[k] for k in y)
        result[rule]['review_requests']=len(route(base,rule)[1])
    return result


def assess_dev(name):
    if name not in ('dev','public'):
        raise ValueError('Development only')
    folder=OUT/'runs'/name
    meta=index(lines(OUT/'panels'/name/'gold.jsonl'))
    base=public_baseline() if name=='public' else {
        r['id']:r['predicted_label'] for r in lines(OLD/'predictions.jsonl') if r['id'] in meta}
    result=compare_dev(name,answers(folder/VERIFIER),answers(folder/AUX),base,meta)
    publish(REPORT/'dev'/name/'guard.json',encoded(result))
    for k,data in result.items():
        m=data['overall']
        print(name,k,m['correct'],m['n'],round(m['macro_f1'],5),
              data.get('review_added'),data.get('review_lost'))
    return result


def select(dev,public):
    from study import gate
    def average(rule):
        return sum(public[rule][s]['macro_f1'] for s in ('anli','control','wanli'))/3
    allowed=[r for r in RULES if gate(dev[r]['overall']) and
             average(r)>=average('baseline')-.02]
    if not allowed:
        return None
    def score(rule):
        return (dev[rule]['overall']['accuracy']+dev[rule]['overall']['macro_f1']+average(rule))/3
    best=max(map(score,allowed))
    return min((r for r in allowed if score(r)>=best-.005),
               key=lambda r:(dev[r]['review_requests']+public[r]['review_requests'],-score(r),r))


if __name__=='__main__':
    print('selection:',select(assess_dev('dev'),assess_dev('public')))
