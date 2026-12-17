"""Data separation and scoring for new, versioned runs. No inference imports."""
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'scripts/general_nli')]
from final_eval import encoded, publish, sha, blind_id, SOURCE, SOURCE_HASH
from ab_factcheck.metrics import compute_metrics
from ab_factcheck.common import LABELS

OUT = ROOT / 'outputs/generalization'
REPORT = ROOT / 'results/generalization'
OLD = ROOT / 'results/general_nli'
SPLIT = ROOT / 'results/benchmark_1209/split.json'
PARTS = {'train': 2567, 'dev': 639, 'confirm1': 590, 'confirm2': 611}
INVALID = "INVALID"


def read(path):
    return json.loads(path.read_bytes())


def lines(path):
    with path.open(encoding='utf8') as f:
        for line in f:
            yield json.loads(line)


def save(path, rows):
    publish(path, b''.join(map(encoded, rows)))


def index(rows):
    data = {}
    for r in rows:
        if r['id'] in data:
            raise ValueError('Duplicate id')
        data[r['id']] = r
    return data


def digest(text):
    return sha(' '.join(text.casefold().split()).encode())


def metrics(gold, pred):
    if not gold or set(gold) != set(pred) or not set(pred.values()) <= set(LABELS) | {INVALID}:
        raise ValueError('Incomplete or invalid predictions')
    return compute_metrics([{'gold_label':g,'predicted_label':pred[k],'parse_status':'ok'}
                            for k,g in gold.items()])


def subset(gold, pred, keys):
    keys = list(keys)
    return metrics({k:gold[k] for k in keys}, {k:pred[k] for k in keys})


def gate(m):
    return m['correct'] * 10 >= 9 * m['n'] and m['macro_f1'] >= .88


def transfer(base, cand):
    names = ('anli','proofwriter')
    delta = {s:cand[s]['macro_f1']-base[s]['macro_f1'] for s in names}
    rec = {y:cand['overall']['classes'][y]['recall']-base['overall']['classes'][y]['recall']
           for y in LABELS}
    return {'macro_delta':delta,'mean_delta':sum(delta.values())/2,'recall_delta':rec,
            'pass':sum(delta.values()) > 1e-12 and min(delta.values()) >= -.02-1e-12
                   and min(rec.values()) >= -.05-1e-12}


def panel(name, pairs):
    inputs, gold = zip(*sorted(pairs, key=lambda pair:pair[0]['id']))
    if set(index(inputs)) != set(index(gold)) or any(set(r) != {'id','claim','evidence'} for r in inputs):
        raise ValueError('Nonblind or misaligned panel')
    folder = OUT/'panels'/name
    save(folder/'input.jsonl', inputs)
    save(folder/'gold.jsonl', gold)
    publish(folder/'manifest.json', encoded({'n':len(inputs), **{
        part:sha((folder/(part+'.jsonl')).read_bytes()) for part in ('input','gold')}}))


def prepare():
    split = read(SPLIT)
    if split['raw_sha256'] != SOURCE_HASH:
        raise ValueError('Unexpected source')
    part = split['partition']
    if Counter(part.values()) != PARTS:
        raise ValueError('Not the original group split')
    seal = read(OLD/'prediction_seal.json')
    if sha((OLD/'predictions.jsonl').read_bytes()) != seal['sha256']:
        raise ValueError('Sealed baseline mismatch')
    # Only join previously released development records. Leave both confirmation groups untouched.
    seen, pairs, subsets, gold, groups = {}, [], defaultdict(list), {}, defaultdict(list)
    blocked = set()
    devdir = ROOT/'outputs/benchmark_1209'
    for r in (x for p in ('train','dev') for x in lines(devdir/(p+'.jsonl'))):
        uid = blind_id(r['id'])
        p = part[r['id']]
        for field in ('group','source_title','orig_id','evidence'):
            val = (r.get(field) or '').strip()
            if val and seen.setdefault((field,val),p) != p:
                raise ValueError('Component crosses partitions')
        blocked.add(digest(r['evidence']))
        g = digest(r.get('source_title') or r['group'])
        y = r['label']
        gold[uid] = y
        src = r['id'].split('_')[0]
        subsets[p].append(uid)
        if p not in ('train','dev'):
            raise ValueError('Unexpected nondevelopment row')
        pair = ({'id':uid,'claim':r['claim'],'evidence':r['evidence']},
                {'id':uid,'label':y,'source':src,'group':g,'part':p})
        pairs.append(pair)
        if p == 'train':
            groups[(src,g)].append(pair)
    if len(gold)!=PARTS['train']+PARTS['dev'] or len(pairs)!=len(gold):
        raise ValueError('Incomplete development data')
    baseline = {r['id']:r['predicted_label'] for r in lines(OLD/'predictions.jsonl') if r['id'] in gold}
    for name in ('train','dev'):
        panel(name,[x for x in pairs if x[1]['part']==name])
    pilot = []
    for s in ('r2a','r2b'):
        for group in sorted((g for src,g in groups if src == s),key=lambda g:digest('pilot42/'+g)):
            pilot.extend(groups[s,group])
            if sum(x[1]['source']==s for x in pilot) >= 80:
                break
    panel('pilot',pilot)
    subsets['pilot'] = [x[0]['id'] for x in pilot]
    for path in [ROOT/'outputs/general_nli'/s for s in ('public_panel/dev_input.jsonl',
                 'public_panel/qual_input.jsonl','long_public/input.jsonl')]:
        blocked.update(digest(r['evidence']) for r in lines(path))
    publish(OUT/'blocked.json',encoded(sorted(blocked)))
    report = {'overall':metrics(gold,baseline), **{s:subset(gold,baseline,ids)
              for s,ids in subsets.items()}}
    # Only summarize failures for designated development partitions.
    diag = {}
    for row in lines(ROOT/'outputs/general_nli/final/method/primary/responses.jsonl'):
        k = row['id']
        if baseline.get(k) != INVALID:
            continue
        text = row['text']
        reason = str(row.get('finish_reason'))
        reason += '/after_think' if '</think>' in text else '/no_think_end'
        diag[k] = reason
    if len(diag) != report['dev']['invalid']+report['train']['invalid']:
        raise ValueError('Incomplete diagnostics')
    report['dev_failures'] = dict(Counter(diag.values()))
    report['inputs'] = {'data':SOURCE_HASH,'split':sha(SPLIT.read_bytes()),'baseline':seal['sha256']}
    publish(REPORT/'baseline.json',encoded(report))
    for s,m in report.items():
        if 'accuracy' in m:
            print(s,m['correct'],m['n'],round(m['accuracy'],5),round(m['macro_f1'],5),m['invalid'])
    print(report['dev_failures'])


if __name__ == '__main__':
    prepare()
