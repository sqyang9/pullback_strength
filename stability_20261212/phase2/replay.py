"""Fixed-rule, pre-open risk allocation. No writes outside this folder."""
from pathlib import Path
import sys, json, hashlib
from collections import Counter
import numpy as np
import pandas as pd
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(ROOT))
from signals import dates,load
from simulate import inside,simulate
from robust import hour
END="2026-07-31"
RULES=['base','base5','combo5']
SCENARIOS=['open','slip','hour']

def decision(x,j,p,ceiling,wait):
    if not wait:
        return j
    c,l=x[4],x[3]
    for k in range(j+1,min(len(c),j+6)):
        if l[k]<p:
            return None
        if c[k]>c[k-1] and inside(c[k],p,ceiling):
            return k
    return None

def quote(scenario,op,p,ceiling,bars,scale):
    # Read only the first hour and the subsequent OPEN. No second-hour range or afternoon test.
    price=op
    if scenario=='hour':
        if bars is None:
            return 'missing_hour',None
        first=bars[bars.clock=='10:30']
        following=bars[bars.clock=='11:30']
        if len(first)!=1 or len(following)!=1:
            return 'missing_hour',None
        f=first.iloc[0]
        if not np.isfinite([f.open,f.low,f.close,following.open.iloc[0]]).all() or abs(f.open*scale-op)>.001*op:
            return 'bad_hour',None
        if f.low*scale<p or not inside(f.close*scale,p,ceiling):
            return 'first_hour',None
        price=following.open.iloc[0]*scale
    slip=0 if scenario=='open' else .001
    if not inside(price,p,ceiling):return 'outside',None
    if not inside(price*(1+slip),p,ceiling):return 'slippage',None
    return 'fill',price*(1+slip)

def path(x,ds,row,k,scenario,rule,tomorrow,bars):
    b=k+1
    if b>=len(ds) or ds[b]!=tomorrow:
        return dict(status='no_next_bar')
    # Ratio is the adjustment factor on the session, not a close-price signal.
    state,price=quote(scenario,x[1,b],row.pivot,row.close_t0,bars,x[4,b]/x[6,b])
    if state!='fill': return dict(status=state)
    if row.j+60>=len(ds):return dict(status='censored')
    y=x.copy()
    y[1,b]=price
    if scenario=='hour':
        # First hour cannot have breached the original stop; same-day high never used to sell.
        assert bars is not None
    t=simulate(y,b,row.j+60,row.pivot,'combo' if rule=='combo5' else 'base')
    slip=0 if scenario=='open' else .001
    net=t['gross']-.002*t['fee']-slip*(t['fee']+t['gross'])
    return dict(status=state,sell=ds[t['sell']],price=price,width=t['width'],net=net,
                cost40=net-.002*t['fee'],delay=t['delay'],reason=t['reason'],day1_break=x[3,b]<row.pivot)

def allocate(d):
    # Decisions use only eligibility and prior positions, never future quote availability.
    held={}
    picks=[]
    for r in d.sort_values(['buy','sym','d0','d1']).itertuples():
        if held.get(r.sym,'')>=r.buy:continue
        picks.append(r.Index)
        held[r.sym]=r.sell if r.status=='fill' else r.buy
    a=d.loc[picks].copy()
    a['planned']=a.groupby('buy').sym.transform('size')
    a['fill']=a.status.eq('fill').astype(int)
    a['weight']=1./a.planned
    a['used']=a.weight*a['fill']
    a['net']=a.net.fillna(0.)
    a['cost40']=a.cost40.fillna(0.)
    a['capped']=a.net*a.weight
    a['win3']=(a.net>=3).astype(int)
    assert not a.duplicated(['buy','sym']).any()
    assert np.allclose(a.groupby('buy').weight.sum(),1)
    assert a.groupby('buy').used.sum().max()<=1+1e-10
    return a

def build(tag):
    sessions=pd.read_csv(ROOT/(tag+'_market.csv')).date.tolist()
    calendar=dict(zip(sessions,sessions[1:]))
    e=pd.read_parquet(ROOT/(tag+'_events.parquet'))
    e=e[e.d1.between('2016-01-01' if tag=='archive' else '2023-12-01',END)].copy()
    rows=[]; records=[]
    for sym,g in e.groupby('sym'):
        x=load(tag,sym)
        ds=dates(x[0])
        hourly=None
        if g.d1.max()>='2022-12-01':
            h=hour(sym)
            if h is not None:
                h=h[h.index>='2022-12-01'].copy()
                h['clock']=pd.to_datetime(h.datetime).dt.strftime('%H:%M')
                hourly=h
        for r in g.itertuples():
            assert ds[r.j]==r.d1 and ds[r.i]==r.d0
            anchor=sym+'_'+r.d0+'_'+r.d1
            records.append(dict(anchor=anchor,sym=sym,d0=r.d0,d1=r.d1,mature=r.j+60<len(ds)))
            for wait in (False,True):
                k=decision(x,r.j,r.pivot,r.close_t0,wait)
                if k is None:continue
                buy=calendar[ds[k]]
                bars=hourly.loc[[buy]] if hourly is not None and buy in hourly.index else None
                for scenario in SCENARIOS:
                    if scenario=='hour' and buy<'2023':continue
                    for rule in (['base5','combo5'] if wait else ['base']):
                        t=path(x,ds,r,k,scenario,rule,buy,bars)
                        rows.append(dict(tag=tag,scenario=scenario,rule=rule,anchor=anchor,sym=sym,d0=r.d0,
                                         d1=r.d1,decision=ds[k],buy=buy,pivot=r.pivot,ceiling=r.close_t0,**t))
    d=pd.DataFrame(rows)
    anchors=pd.DataFrame(records)
    a=pd.concat([allocate(g) for _,g in d.groupby(['scenario','rule'])],ignore_index=True)
    assert not a.status.eq('censored').any(),a[a.status=='censored']
    assert (a.buy>a.decision).all()
    f=a[a.status=='fill']
    assert (f.sell>f.buy).all() and f.width.round(12).between(.03,.05,inclusive='left').all()
    assert (f.price<f.ceiling).all()
    anchors.to_csv(HERE/(tag+'_anchors.csv'),index=False)
    a.to_csv(HERE/(tag+'_orders.csv'),index=False)
    q=a[a.d1>=('2017' if tag=='archive' else '2024')]
    print(tag,anchors.mature.value_counts().to_dict(),'overlap/duplicate',len(d)-len(a),flush=True)
    print(q.groupby(['scenario','rule','status']).size().unstack(fill_value=0).to_string())
    print(q.groupby(['scenario','rule']).agg(fills=('fill','sum'),raw=('net','sum'),used=('used','sum'),cap=('capped','sum')).round(3))
    return a

if __name__=='__main__':
    for name in ('archive','factor'):build(name)
