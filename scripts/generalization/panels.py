"""Deterministic external sources. Only public and contrast panels are for development."""
import json
import re
from collections import defaultdict,Counter
from urllib.request import urlopen
from study import ROOT,OUT,REPORT,lines,read,panel,publish,digest,encoded,sha,LABELS

FILES = {
    'anli':('facebook/anli/resolve/8e4813d81f46d313dac7892e1c28076917cfcdf9/plain_text/test_r2-00000-of-00001.parquet',
            'df5daccdd5623cfcaa34be0100721783485f4181a42796b1d0ac0cd7601e7acb'),
    'proofwriter':('rlhf-and-friends/proofwriter/resolve/9be2d7bac9fe776c2b9155259a907838e90cf559/OWA/test.parquet',
                   '03305265ef072de219cb10718366d652734bcd0e5ca615c22d3f6d726246475c')}
S,R,U='SUPPORTS','REFUTES','NOT ENOUGH INFO'


def pair(source,claim,evidence,label,group=None):
    if not claim.strip() or not evidence.strip() or label not in LABELS:
        raise ValueError('Bad example')
    uid=digest(evidence+'\0'+claim)[:24]
    return ({'id':uid,'claim':claim,'evidence':evidence},
            {'id':uid,'source':source,'group':group or digest(evidence),'label':label})


def public():
    rows=[]
    for folder,inputs,answers in [('public_panel','dev_input','dev_gold'),('long_public','input','gold')]:
        root=ROOT/'outputs/general_nli'/folder
        labels={r['id']:r for r in lines(root/(answers+'.jsonl'))}
        for r in lines(root/(inputs+'.jsonl')):
            g=labels[r['id']]
            rows.append(pair(g.get('source','control'),r['claim'],r['evidence'],g['label']))
    if len(rows)!=192:
        raise ValueError('Wrong historical panel')
    panel('public',rows)


def folio():
    url=('https://raw.githubusercontent.com/Yale-LILY/FOLIO/'
         '5d7bb84c7edab3fb358e057d2807f19cf5cf5e2d/data/v0.0/folio-validation.jsonl')
    expected='6922c988ef10987bd6545568ee8e63e897af80994591fa20539767da58f8e3d1'
    path=OUT/'sources/folio-dev.jsonl'
    if not path.exists():
        with urlopen(url,timeout=60) as stream:
            data=stream.read()
        if sha(data)!=expected:
            raise ValueError('Unexpected FOLIO release')
        publish(path,data)
    if sha(path.read_bytes())!=expected:
        raise ValueError('Changed FOLIO development data')
    rows=[pair('folio',r['conclusion'],'\n'.join(r['premises']),{'True':S,'False':R,'Uncertain':U}[r['label']])
          for r in lines(path)]
    panel('folio',rows)
    publish(REPORT/'folio.json',encoded({'url':url,'sha256':expected,'n':len(rows)}))


def contrast():
    entries=[]
    # Triplets with matched surface forms; every contrast has a renamed twin.
    for i in range(80):
        name=('Rin','Amal','Sky','Sam','Jo','Val','Lee','Kit')[i%8]+f' {i+1}'
        loc=('Orchid','Maple','Spruce','Amber','Cliff')[i//8%5]
        for rename,n in enumerate((name,'Mira '+str(i+90))):
            if i<40:
                c=f'{n} attended the {loc} review.'
                evs=[f'The minutes confirm {n} was present at the {loc} review.',
                     f'The minutes confirm {n} was absent from the {loc} review.',
                     f'The organizer invited {n} to the {loc} review.']
                src='narrative'
            else:
                c=f'{n} can enter the {loc} archive.'
                prefix=(f'All fellows may enter the {loc} archive. No visitors may enter it. '
                        f'The {loc} archive is on the first floor. ')
                evs=[prefix+n+' is '+x+'.' for x in ('a fellow','a visitor','a musician')]
                src='rules'
            for y,e in zip((S,R,U),evs):
                a,b=pair(src,c,e,y,digest('scenario/'+str(i)))
                b['rename']=rename
                entries.append((a,b))
    panel('contrast',entries)


def partition(groups,count=3):
    blocks=[[] for _ in range(count)]
    for g,rows in sorted(groups.items(),key=lambda x:(-len(x[1]),digest('42/'+x[0]))):
        min(blocks,key=len).extend(rows)
    return blocks


def fetch(name):
    import pyarrow.parquet as pq
    link,expected=FILES[name]
    path=OUT/'sources'/(name+'.parquet')
    if not path.exists():
        with urlopen('https://huggingface.co/datasets/'+link,timeout=120) as stream:
            data=stream.read()
        if sha(data)!=expected:
            raise ValueError('Download fingerprint mismatch')
        publish(path,data)
    if sha(path.read_bytes())!=expected:
        raise ValueError('Source fingerprint mismatch')
    return pq.read_table(path)


def acceptance():
    blocked=set(read(OUT/'blocked.json'))
    for name in ['public','contrast','folio']:
        blocked.update(digest(x['evidence']) for x in lines(OUT/'panels'/name/'input.jsonl'))
    a=defaultdict(list)
    seen={}
    def add(group,row):
        uid=row[0]['id']
        if uid in seen and seen[uid]!=row[1]['label']:
            raise ValueError('Conflicting external labels')
        if uid not in seen:
            seen[uid]=row[1]['label']
            group.append(row)
    for r in fetch('anli').to_pylist():
        g=digest(r['premise'])
        if g not in blocked:
            add(a[g],pair('anli',r['hypothesis'],r['premise'],(S,U,R)[r['label']]))
    blocked.update(a)
    batches=partition(a)
    theories=defaultdict(list)
    for theory in fetch('proofwriter').to_pylist():
        txt=theory['theory_text']
        g=digest(txt)
        if g in blocked:
            continue
        for q in theory['questions']:
            add(theories[g],pair('proofwriter',q['text'],txt,{'True':S,'False':R,'Unknown':U}[q['answer']]))
    groups=iter(sorted(theories,key=lambda g:digest('42/world/'+g)))
    manifests={}
    used=set()
    for i,rows in enumerate(batches,1):
        worlds=[]
        while len(worlds)<330:
            worlds.extend(theories[next(groups)])
        totals={}
        for source,items in [('anli',rows),('proofwriter',worlds)]:
            keys={b['group'] for a,b in items}
            if used & keys or {b['label'] for a,b in items}!=set(LABELS):
                raise ValueError('Batch overlap or absent class')
            used.update(keys)
            totals[source]={'n':len(items),'groups':len(keys)}
        name='external'+str(i)
        panel(name,rows+worlds)
        manifests[name]={**totals,**read(OUT/'panels'/name/'manifest.json')}
    publish(REPORT/'external.json',encoded({'sources':FILES,'batches':manifests,'seed':42}))
    print({k:v['n'] for k,v in manifests.items()})


if __name__=='__main__':
    public()
    contrast()
    folio()
    acceptance()
