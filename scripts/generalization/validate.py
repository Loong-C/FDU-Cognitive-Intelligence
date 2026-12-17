"""Freeze and run the selected procedure with independent scoring and resumable shards."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
from pathlib import Path
from time import monotonic, sleep

from study import (OLD, OUT, REPORT, ROOT, HERE, lines, index, read, sha, encoded,
                   publish, INVALID, gate, save)
from assess import project_score, external_score, seal, answers
from infer import extension
from budgeted_judge import MODEL_MANIFEST_SHA256
from policy import BASE, FALLBACK, REVIEW, AUX, VERIFIER, select, assess_dev, apply, route


def code_hashes():
    files=list(HERE.glob('*.py'))
    files.extend(ROOT/'scripts/general_nli'/s for s in ('resident_judge.py','resident.py',
        'ssh_transport.py','ssh_judge.py','budgeted_judge.py','context_budget.py','final_eval.py'))
    files.extend(ROOT/'src/ab_factcheck'/s for s in ('metrics.py','common.py'))
    return {str(p.relative_to(ROOT).as_posix()):sha(p.read_bytes()) for p in files}


def fingerprint(path):
    return sha(path.read_bytes())


def freeze(attempt):
    if attempt<1:
        raise ValueError('Bad attempt number')
    for i in range(1,attempt):
        if read(REPORT/f'attempt-{i:03d}'/'outcome.json')['pass']:
            raise ValueError('Previous procedure already passed')
    report=REPORT/f'attempt-{attempt:03d}'
    rule=select(assess_dev('dev'),assess_dev('public'))
    if not rule:
        print('No candidate qualified. All confirmation panels remain closed.')
        return None
    previous=read(OLD/'prediction_seal.json')
    model=read(REPORT/'base_model_verification.json')
    if (model['record_sha256']!=MODEL_MANIFEST_SHA256
            or fingerprint(OLD/'predictions.jsonl')!=previous['sha256']):
        raise ValueError('Wrong model or changed primary predictions')
    evidence=[REPORT/'PROTOCOL.md',REPORT/'external.json',REPORT/'baseline.json',
              OLD/'blind_input.json',OLD/'prediction_seal.json']
    for name in ('dev','public'):
        evidence.append(REPORT/'dev'/name/'guard.json')
        for stage,spec in [(AUX,FALLBACK),(VERIFIER,REVIEW)]:
            folder=OUT/'runs'/name/stage
            if read(folder/'procedure.json')!=spec:
                raise ValueError('Development procedure mismatch')
            evidence.extend([folder/'seal.json',folder/'procedure.json',folder/'primary/identity.json'])
    identity={'attempt':attempt,'model':MODEL_MANIFEST_SHA256,'code':code_hashes(),
              'baseline':previous['sha256'],'rule':rule,'primary':BASE,'recovery':FALLBACK,
              'review':REVIEW,'evidence':{str(x.relative_to(ROOT).as_posix()):fingerprint(x) for x in evidence}}
    for i in range(1,attempt):
        old=read(REPORT/f'attempt-{i:03d}'/'freeze.json')
        if all(old.get(k)==identity[k] for k in ('primary','recovery','review','rule')):
            raise ValueError('A completed candidate may not be resubmitted')
    publish(report/'freeze.json',encoded(identity))
    return identity


def verify(identity):
    if code_hashes()!=identity['code'] or any(fingerprint(ROOT/p)!=h for p,h in identity['evidence'].items()):
        raise ValueError('Changed code or evidence after freeze')


def scan(path,expected):
    if fingerprint(path)!=expected:
        raise ValueError('Changed blind file')
    rows=index(lines(path))
    if any(set(r)!={'id','claim','evidence'} for r in rows.values()):
        raise ValueError('Unexpected field')
    return rows


def worker(blocks,spec,device,folder):
    for i,items in blocks:
        dest=folder/f'block-{i:04d}'
        if (dest/'seal.json').exists():
            if answers(dest).keys()!=set(r['id'] for r in items):
                raise ValueError('Incompatible cached block')
            continue
        started=monotonic()
        p=extension(spec['mode'],spec['budget'],spec['thinking'],items,device,dest)
        seal(dest,p,[r['id'] for r in items])
        publish(dest/'timing.json',encoded({'seconds':monotonic()-started,'device':device}))
        print(folder.name,'completed',i,len(p),flush=True)


def stage(inputs,spec,devices,folder):
    if not inputs:
        return {}
    ordered=[inputs[k] for k in sorted(inputs)]
    blocks=list(enumerate(ordered[i:i+120] for i in range(0,len(ordered),120)))
    publish(folder/'inputs.json',encoded({'sha256':sha(encoded(ordered)),'procedure':spec}))
    pending=[b for b in blocks if not (folder/f'block-{b[0]:04d}'/'seal.json').exists()]
    if pending:
        with ProcessPoolExecutor(max_workers=len(devices),mp_context=mp.get_context('spawn')) as pool:
            tasks=[pool.submit(worker,pending[j::len(devices)],spec,card,folder)
                   for j,card in enumerate(devices) if j<len(pending)]
            for task in tasks:
                task.result()
    data={}
    for i,rows in blocks:
        preds=answers(folder/f'block-{i:04d}')
        if set(preds)!={r['id'] for r in rows}:
            raise ValueError('Wrong block membership')
        data.update(preds)
    if set(inputs)!=set(data):
        raise ValueError('Missing records')
    return data


def archived_review(tag,rows):
    folder=OUT/'runs/dev'/tag
    inputs=index(lines(OUT/'panels/dev/input.jsonl'))
    saved=answers(folder)
    if set(saved)!=set(inputs) or any(rows[k]!=inputs[k] for k in inputs):
        raise ValueError('Different development inputs')
    # Prior pilot generated exactly this review, before its separate fallback.
    if tag==VERIFIER:
        from ssh_judge import extract
        pilot=index(lines(OUT/'panels/pilot/input.jsonl'))
        receipts=OUT/'runs/pilot/audit-1536-1-ground/primary/receipts'
        for path in sorted(receipts.glob('*.json')):
            for response in read(path):
                k=response['id'].removesuffix('_0')
                if k in saved or k not in pilot or rows[k]!=pilot[k]:
                    raise ValueError('Pilot receipt mismatch')
                saved[k]=extract(response,'ordinary-think')
    else:
        pilot=index(lines(OUT/'panels/pilot/input.jsonl'))
        for k,val in answers(OUT/'runs/pilot'/tag).items():
            if k in saved or rows[k]!=pilot[k]:
                raise ValueError('Pilot input mismatch')
            saved[k]=val
    return saved


def predict(identity,rows,base,devices,out,project=False):
    if set(base)!=set(rows):
        raise ValueError('Incomplete primary output')
    recover,review=route(base,identity['rule'])
    results=[]
    for ids,tag,spec,name in ((recover,AUX,FALLBACK,'recovery'),(review,VERIFIER,REVIEW,'review')):
        prior=archived_review(tag,rows) if project else {}
        todo={k:rows[k] for k in ids if k not in prior}
        print(name,len(ids),'cached',len(ids)-len(todo),'remaining',len(todo),flush=True)
        prior.update(stage(todo,spec,devices,out/name))
        results.append(prior)
    seal(out,apply(base,*results,identity['rule']),rows)


def run(attempt,devices):
    key=f'attempt-{attempt:03d}'
    report=REPORT/key
    if (report/'outcome.json').exists():
        print('Already evaluated',read(report/'outcome.json'))
        return
    identity=freeze(attempt)
    if identity is None:
        return
    verify(identity)
    folder=OUT/key/'project'
    if not (folder/'seal.json').exists():
        rows=scan(ROOT/'outputs/general_nli/final/input.jsonl',read(OLD/'blind_input.json')['sha256'])
        base={k:r['predicted_label'] for k,r in index(lines(OLD/'predictions.jsonl')).items()}
        if len(rows)!=4407:
            raise ValueError('Wrong project coverage')
        predict(identity,rows,base,devices,folder,True)
    verify(identity)
    scores=project_score(folder)
    publish(report/'project.json',encoded(scores))
    print('project',[(s,scores[s]['correct'],scores[s]['macro_f1']) for s in ('overall','holdout')],flush=True)
    success=False
    if scores['pass']:
        prior=sum((REPORT/f'attempt-{i:03d}'/'external-slot.json').exists() for i in range(1,attempt))
        name='external'+str(prior+1)
        panel=read(REPORT/'external.json')['batches'][name]
        publish(report/'external-slot.json',encoded({'name':name,'panel':panel}))
        rows=scan(OUT/'panels'/name/'input.jsonl',panel['input'])
        ext=OUT/key/name
        base=stage(rows,BASE,devices,ext/'baseline')
        seal(ext/'baseline',base,rows)
        predict(identity,rows,base,devices,ext/'candidate')
        verify(identity)
        result=external_score(name,ext/'baseline',ext/'candidate')
        publish(report/'external.json',encoded(result))
        success=result['transfer']['pass']
    publish(report/'outcome.json',encoded({'pass':success}))
    print('All conditions met:',success)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('attempt',type=int)
    parser.add_argument('--devices',nargs='+',type=int,required=True,choices=range(6))
    args=parser.parse_args()
    if len(set(args.devices))!=len(args.devices):
        parser.error('Device list must contain unique card numbers')
    run(args.attempt,args.devices)
