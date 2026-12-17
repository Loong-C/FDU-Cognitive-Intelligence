"""Synthetic only. Do not load project records, production receipts, or the network."""
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts/generalization'))
from study import gate, metrics, transfer, index, panel, publish, lines
from panels import pair, partition, S, R, U
import study


def test_invalid_and_gate():
    gold = dict(a=S, b=R, c=U)
    m = metrics(gold, {**gold, 'c':'INVALID'})
    assert m['invalid']==1 and m['accuracy']==2/3 and m['macro_f1']==2/3
    with pytest.raises(ValueError):
        metrics(gold, {'a':S})
    with pytest.raises(ValueError):
        metrics(gold, {**gold,'a':'YES'})
    assert gate(dict(correct=3967,n=4407,macro_f1=.88))
    assert not gate(dict(correct=3966,n=4407,macro_f1=.99))
    assert not gate(dict(correct=1080,n=1201,macro_f1=.99))
    assert not gate(dict(correct=1081,n=1201,macro_f1=.87999))


def test_external_gate():
    def scores(a,b,r):
        return {'anli':{'macro_f1':a},'proofwriter':{'macro_f1':b},
                'overall':{'classes':{y:{'recall':r if y==R else .9} for y in (S,R,U)}}}
    base=scores(.8,.7,.9)
    assert transfer(base,scores(.78,.73,.85))['pass']
    assert not transfer(base,scores(.8,.7,.9))['pass']
    assert not transfer(base,scores(.77,.9,.9))['pass']
    assert not transfer(base,scores(.85,.8,.84))['pass']


def test_blind_panel(tmp_path,monkeypatch):
    monkeypatch.setattr(study,'OUT',tmp_path)
    row=pair('demo','A is blue','A is blue',S)
    panel('demo',[row])
    blind=list(lines(tmp_path/'panels/demo/input.jsonl'))
    assert set(blind[0])=={'id','claim','evidence'}
    with pytest.raises(ValueError):
        panel('bad',[({**row[0],'source':'test'},row[1])])
    with pytest.raises(ValueError):
        index(blind+blind)
    with pytest.raises(ValueError):
        publish(tmp_path/'panels/demo/input.jsonl',b'x')


def test_group_partition_is_stable():
    groups={str(i):[str(i)]*(1+i%4) for i in range(16)}
    blocks=partition(groups)
    assert blocks==partition(dict(reversed(list(groups.items()))))
    assert all(sum(k in block for block in blocks)==1 for k in groups)
    assert sum(map(len,blocks))==sum(map(len,groups.values()))


def test_seals_and_score(tmp_path):
    from assess import seal, answers, audited
    y=dict(a=S,b=R,c=U)
    p=dict(a=S,b=U,c='INVALID')
    seal(tmp_path,p,y)
    assert answers(tmp_path)==p
    assert audited(y,p,y)['correct']==1
    with pytest.raises(ValueError):
        seal(tmp_path,y,y)
    (tmp_path/'answers.jsonl').write_bytes(b'')
    with pytest.raises(ValueError):
        answers(tmp_path)


def test_cascade_preserves_invalid_and_fallback():
    from assess import combine
    p=dict(a=S,b=R,c='INVALID',d='INVALID',e=U)
    q=dict(a=U,b=S,c='INVALID',d=R,e=S)
    assert combine(p,q,'fallback')==dict(p,d=R)
    assert combine(p,q,'veto')==dict(p,a=U,d=R)
    assert combine(p,q,'check')==dict(p,a=U,b=U,d=R)
    with pytest.raises(ValueError):
        combine(p,{},'check')


def test_second_opinion_must_finish_and_identify_a_gap():
    from policy import apply, route
    base=dict(a=S,b=R,c=U,d='INVALID',e=R,f=S)
    assert route(base,'both')==({'d'},{'a','b','e','f'})
    checks=dict(a=U,b=U,e='INVALID',f=R)
    assert apply(base,{'d':S},checks,'both')==dict(a=U,b=U,c=U,d=S,e=R,f=S)
    assert apply(base,{'d':S},checks,'refutation')==dict(a=S,b=U,c=U,d=S,e=R,f=S)
    with pytest.raises(ValueError):
        apply(base,{},checks,'both')
    with pytest.raises(ValueError):
        apply(base,{'d':S},{},'support')


def test_selector_requires_development_quality_and_generalization():
    from policy import select,RULES
    def batch(a,f,cost):
        score=dict(correct=a,n=100,accuracy=a/100,macro_f1=f)
        return dict(overall=score,anli=score,control=score,wanli=score,review_requests=cost)
    public={s:batch(78,.78,20) for s in [*RULES,'baseline']}
    dev={s:batch(89,.9,20) for s in RULES}
    assert select(dev,public) is None
    dev['both']=batch(93,.93,80)
    assert select(dev,public)=='both'
    public['both']=batch(72,.74,80)
    assert select(dev,public) is None
    dev['refutation']=batch(92,.91,35)
    assert select(dev,public)=='refutation'
