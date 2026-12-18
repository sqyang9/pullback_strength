"""Audit of two fourth-stage accounts using only the three published CSVs."""
from pathlib import Path
from itertools import groupby
import csv,hashlib,statistics
from collections import Counter
from math import isclose
D=Path(__file__).resolve().parent.parent

def read(file):
    with (D/(file+'.csv')).open(encoding='utf-8-sig',newline='') as f:
        for i,q in enumerate(csv.DictReader(f)):
            if q['source']!='archive' or not '2023-01-01'<=q['buy']<='2026-07-31':continue
            if file=='plans':q['id']=str(i)
            elif (q['period'],q['scenario'],q['style'],q['k'])!=('history','normal','H','1'):continue
            yield q
plans=list(read('plans'))
assert len(plans)==958==len({(p['buy'],p['sym']) for p in plans})
def compare(obs,exp):
    for k,v in exp.items():
        if isinstance(v,float):
            assert isclose(float(obs[k]),v,abs_tol=5e-8),(obs,k,v)
        else:
            assert obs[k]==str(v),(obs,k,v)
def ranks(rows):
    scores=Counter()
    for feature,mult in [('plan_width',1),('rs60',-1),('hour_ret',-1)]:
        vals=sorted((float(z[feature])*mult,z['sym']) for z in rows)
        for _,items in groupby(enumerate(vals,1),key=lambda x:x[1][0]):
            group=list(items)
            mid=statistics.mean(rank for rank,_ in group)
            for _,(_,stock) in group:scores[stock]+=mid
    ordered=sorted(scores,key=lambda s:(scores[s],hashlib.sha256(('phase4/'+s).encode()).digest()))
    return {s:i+1 for i,s in enumerate(ordered)}
def test(mode):
    traces=[x for x in read('decisions') if x['env']==mode]
    trades=[x for x in read('selected') if x['env']==mode]
    dec={x['id']:x for x in traces}
    trd={x['id']:x for x in trades}
    assert len(dec)==len(traces)==len(plans) and len(trd)==len(trades)
    ledger=[]; peak=peakR=0; tied=0
    for dt,items in groupby(sorted(plans,key=lambda p:p['buy']),key=lambda p:p['buy']):
        all_rows=list(items)
        assert len({x['morning'] for x in all_rows})==1
        # Recompute slot usage from the permanent fill ledger; retain the sell date.
        live=[v for v in ledger if v['sell']>=dt]
        active=set(x['sym'] for x in live)
        assert len(active)==len(live)<=4
        free=4-len(active)
        allowed=[r for r in all_rows if r['sym'] not in active]
        n=len(allowed)
        strong=n>=2 and float(all_rows[0]['morning'])>.5
        permit=strong or (mode=='reserve' and free>=3)
        risk=1.0 if strong else .5
        priority=ranks(allowed)
        attempt=[]
        for q in all_rows:
            r=priority.get(q['sym'],0)
            reason='held' if r==0 else 'gate' if not permit else 'full' if not free else 'rank' if r>1 else 'attempt'
            compare(dec.pop(q['id']),dict(buy=dt,sym=q['sym'],raw=len(all_rows),eligible=n,free=free,gate=int(permit),rank=r,decision=reason))
            if reason=='attempt':attempt.append(q)
        assert len(attempt)==int(n>0 and permit and free>0)
        if not attempt:continue
        order=attempt[0]
        price=float(order['quote']) if order['quote'] else None
        pivot=float(order['pivot']);ceiling=float(order['ceiling'])
        ok=lambda x: .03-1e-12<=1-pivot/x<.05-1e-12 and x<ceiling-1e-12
        why='missing' if not price else 'outside' if not ok(price) else 'slippage' if not ok(price*1.001) else 'fill'
        filled=why=='fill'
        assert int(order['fill'])==int(filled) and order['status']==why
        sel=trd.pop(order['id'])
        net=float(order['net_H'])*risk if filled else 0.
        stress=net-.002*risk/(1-pivot/(price*1.001)) if filled else 0.
        compare(sel,dict(buy=dt,sym=order['sym'],sell=order['sell_H'] if filled else '',fill=int(filled),weight=risk,net=net,stress=stress,eligible=n,free=free,status=why))
        if filled:
            assert order['sell_H']>dt and order['sym'] not in active
            ledger.append(dict(sym=order['sym'],buy=dt,sell=order['sell_H'],net=net,stress=stress,risk=risk))
            peak=max(peak,len(live)+1)
            peakR=max(peakR,sum(v['risk'] for v in live)+risk)
    assert not dec and not trd and peak<=4 and peakR<=4
    print(mode,Counter(r['decision'] for r in traces),Counter(r['status'] for r in trades))
    print('attempts',len(trades),'filled',len(ledger),'weights',Counter(q['risk'] for q in ledger),'peak',peak,'peakR',peakR)
    print('used',sum(q['risk'] for q in ledger),'net',sum(q['net'] for q in ledger),'net_ex25',sum(q['net'] for q in ledger if q['buy'][:4]!='2025'),'stress',sum(q['stress'] for q in ledger),'wins',sum(q['net']>0 for q in ledger),'beyond',sum(q['sell']>'2026-07-31' for q in ledger))
    print('unused',sum(float(r['weight']) for r in trades if r['fill']=='0'),'unallocated',sum(1-float(r['weight']) for r in trades))
for mode in ('joint','reserve'):test(mode)
