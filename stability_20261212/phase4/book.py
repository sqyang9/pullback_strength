"""Portfolio of equal initial risk units. All ranking inputs known by 10:30."""
from pathlib import Path
import pandas as pd
import numpy as np
import hashlib
from collections import defaultdict
from functools import lru_cache
D=Path(__file__).resolve().parent
STUDY_END='2026-07-31'
MAIN='joint'
GATES=['all','dense','prev','up','joint']
RANKS=['hash','tight','strong','burst','mix']
COLUMNS=['source','sym','buy','d0','plan_width','rs60','hour_ret','m20_prev','morning']
def csv(z,name):
    pd.DataFrame(z).to_csv(D/(name+'.csv'),index=False,encoding='utf-8-sig',float_format='%.10g')
def read_plans():
    f=pd.read_csv(D/'plans.csv',dtype={'sym':str})
    assert not f.duplicated(['source','buy','sym']).any()
    return f
def gate(mode,n,p,u):
    if mode=='all':return True
    if mode=='dense':return n>=3
    if mode=='prev':return p>.5
    if mode=='up':return u>.5
    if mode=='joint':return n>=2 and u>.5
    if mode=='either':return n>=3 or u>.5
    if mode=='reserve':return True
    raise KeyError(mode)
@lru_cache(maxsize=None)
def key(s):
    return hashlib.sha256(('phase4/'+s).encode()).hexdigest()
def arrangement(a,method,rng=None):
    # 'a' contains no execution outcome or post-signal inputs.
    if len(a)<2:return a
    if method=='random':return sorted(a,key=lambda t:rng[t.Index])
    if method=='hash':return sorted(a,key=lambda t:key(t.sym))
    if method in ['tight','strong','burst']:
        fun={'tight':lambda x:x.plan_width,'strong':lambda x:-x.rs60,'burst':lambda x:-x.hour_ret}[method]
        return sorted(a,key=lambda t:(fun(t),key(t.sym)))
    assert method=='mix'
    def score(t):
        # Twice the sum of midranks, excluding the constant offsets.
        return sum(2*int(x.plan_width<t.plan_width)+int(x.plan_width==t.plan_width)+
                   2*int(x.rs60>t.rs60)+int(x.rs60==t.rs60)+
                   2*int(x.hour_ret>t.hour_ret)+int(x.hour_ret==t.hour_ret) for x in a)
    return sorted(a,key=lambda t:(score(t),key(t.sym)))
def batches(f):
    days=defaultdict(list)
    for r in f[COLUMNS].sort_values(['buy','sym']).itertuples():
        days[r.buy].append(r)
    return list(days.items())
class Book:
    def __init__(self,data):
        self.f=data
        self.days=batches(data)
        self.obs={r.Index:r for r in data.itertuples()}
        self.cache={}
        self.order_cache={}
    def walk(self,env,rank,style,k,scenario='',seed=0,log=False):
        held={};rows=[];trail=[];peak=0
        order=None
        if rank=='random':
            order=dict(zip(self.obs,np.random.default_rng(seed).random(len(self.obs))))
        for dt,raw in self.days:
            held={sym:until for sym,until in held.items() if until>=dt}
            a=[r for r in raw if r.sym not in held]
            n=len(a);free=4-len(held)
            yes=gate(env,n,raw[0].m20_prev,raw[0].morning)
            weight=1./k
            if env=='reserve' and not gate('joint',n,raw[0].m20_prev,raw[0].morning):
                assert k==1
                yes=len(held)<2
                weight=.5
            if not log and (not n or not yes or not free):continue
            code=(rank,tuple(t.Index for t in a))
            if rank=='random':
                orderlist=arrangement(a,rank,order)
            else:
                if code not in self.order_cache:self.order_cache[code]=arrangement(a,rank)
                orderlist=self.order_cache[code]
            selected=orderlist[:min(k,free)] if yes else []
            if log:
                priority={r.Index:i+1 for i,r in enumerate(orderlist)}
                for r in raw:
                    pos=priority.get(r.Index,0)
                    state=('held' if not pos else 'gate' if not yes else 'full' if not free else
                           'rank' if pos>min(k,free) else 'attempt')
                    trail.append((r.Index,dt,r.sym,len(raw),n,free,int(yes),pos,state))
            for r in selected:
                # Access ONLY the selected orders beyond the decision boundary. No backfill.
                q=self.obs[r.Index]
                fill=getattr(q,scenario+'fill')
                sell=getattr(q,scenario+'sell_'+style)
                net=getattr(q,scenario+'net_'+style)
                if fill:
                    assert isinstance(sell,str) and sell>dt and np.isfinite(net)
                    held[r.sym]=sell
                rows.append((r.Index,dt,r.sym,sell if fill else '',fill,weight,net*weight,
                             (net-.002/getattr(q,scenario+'quote_width'))*weight if fill else 0.,
                             n,free,getattr(q,scenario+'status')))
            peak=max(peak,len(held))
        assert peak<=4
        return rows,trail
def records(rows):
    return pd.DataFrame(rows,columns=['id','buy','sym','sell','fill','weight','net','stress','eligible','free','status'])
def trace(rows):
    return pd.DataFrame(rows,columns=['id','buy','sym','raw','eligible','free','gate','rank','decision'])
def streak(z):
    return int(np.diff(np.flatnonzero(np.r_[True,~np.array(z,dtype=bool),True])).max()-1)
@lru_cache(maxsize=None)
def blocks(m):
    a=np.random.default_rng(20261213).integers(0,m,(5000,(m+2)//3))
    return ((a[:,:,None]+np.arange(3))%m).reshape(5000,-1)[:,:m]
def stats(p,start='2023-01-01',end=STUDY_END,ci=True):
    dates=pd.period_range(start[:7],end[:7],freq='M').astype(str)
    z=p[p.buy.between(start,end)]
    g=z[z['fill']==1].sort_values(['sell','sym','buy'])
    if g.empty:return dict(n=0,attempts=len(z),net=0.,used=0.),pd.DataFrame()
    r=g.net;w=g.weight
    ex=g[~g.buy.str.startswith('2025')]
    daily=g.groupby('buy').net.sum()
    exits=g.groupby('sell').net.sum()
    path=np.r_[0.,exits.cumsum().values]
    years=g.groupby(g.buy.str[:4]).net.sum()
    bm=g.groupby(g.buy.str[:7]);em=g.groupby(g.sell.str[:7])
    m=pd.DataFrame({'n':bm.size(),'days':bm.buy.nunique(),'R':bm.net.sum(),'risk':bm.weight.sum(),'closed':em.size(),
                    'wins':em.net.apply(lambda x:(x>0).sum()),'realized':em.net.sum()}).reindex(dates).fillna(0)
    out=dict(attempts=len(z),n=len(g),used=w.sum(),unused=z.weight.sum()-w.sum(),unallocated=z.buy.nunique()-z.weight.sum(),net=r.sum(),avg=r.sum()/w.sum(),
             win=(r>0).mean(),big=(r/w>=3).sum(),cost40=g.stress.sum(),stress25=ex.stress.sum(),ex25=ex.net.sum(),
             ex25day=ex.net.sum()-ex.groupby('buy').net.sum().max(),best_day=daily.idxmax(),top_day=daily.max(),exday=r.sum()-daily.max(),
             exyear=r.sum()-years.max(),best_year=years.idxmax(),pos_years=(years>0).sum(),median_days=m.days.median(),median_n=m.n.median(),
             empty=(m.n==0).sum(),dry=(m.wins==0).sum(),longest_dry=streak(m.wins==0),positive=(m.realized>0).sum(),
             streak=streak(r<0),maxdd=(np.maximum.accumulate(path)-path).max(),worst=(r/w).min(),beyond=(g.sell>end).sum(),
             exposure_days=len(daily),months=len(dates))
    if ci and len(m)>2:
        u=m[['R','risk']].to_numpy()[blocks(len(m))].sum(1)
        out['lo'],out['hi']=np.quantile(u[u[:,1]>0,0]/u[u[:,1]>0,1],[.025,.975])
    return out,m.rename_axis('month').reset_index()
def summary_quick(rows):
    v=[r for r in rows if r[4]]
    x=[r for r in v if r[1][:4]!='2025']
    return dict(n=len(v),net=sum(r[6] for r in v),ex25=sum(r[6] for r in x),stress25=sum(r[7] for r in x),
                hit=sum(r[6]>0 for r in v)/max(1,len(v)))
def replay():
    f=read_plans()
    all_stats=[];all_y=[];all_m=[];executions=[];logs=[];randomrows=[]
    d=f[(f.source=='archive')&(f.buy<=STUDY_END)]
    book=Book(d)
    for gate_id in GATES:
        for k in [1,2]:
            for style in ['H','J']:
                common=dict(env=gate_id,k=k,style=style)
                for rank in RANKS:
                    rows,l=book.walk(gate_id,rank,style,k,log=True)
                    a=records(rows)
                    keyset=dict(**common,ranker=rank)
                    st,m=stats(a)
                    all_stats.append(dict(**keyset,**st))
                    all_m.append(m.assign(**keyset))
                    executions.append(a.assign(**keyset))
                    if rank=='mix':logs.append(trace(l).assign(**keyset))
                    for yr in range(2023,2027):
                        y,_=stats(a,str(yr)+'-01-01',min(STUDY_END,str(yr)+'-12-31'),False)
                        all_y.append(dict(**keyset,year=yr,**y))
                for seed in range(200):
                    v,_=book.walk(gate_id,'random',style,k,seed=seed)
                    randomrows.append(dict(**common,seed=seed,**summary_quick(v)))
        print(gate_id,'finished',flush=True)
    tab=pd.DataFrame(all_stats)
    tab['experience']=(tab.median_days>=4)&(tab.win>=.40)&(tab.streak<31)&(tab.positive>11)
    tab['profit']=(tab.net>0)&(tab.cost40>0)&(tab.ex25>0)&(tab.exday>0)&(tab.pos_years>=3)&(tab.lo>0)
    csv(tab,'summary');csv(all_y,'annual');csv(pd.concat(all_m),'monthly');csv(pd.concat(executions),'attempts')
    csv(pd.concat(logs),'all_decisions');csv(randomrows,'random')
    print('passes',tab[['experience','profit']].sum().to_dict(),flush=True)
    cols='env k style ranker n used median_days win positive streak net ex25 cost40 exday pos_years lo hi'.split()
    print(tab[(tab.ranker=='mix')&(tab.k==1)].round(3)[cols].to_string(index=False))
    print(tab[tab.experience].sort_values('ex25',ascending=False).head(6).round(3)[cols].to_string(index=False))
if __name__=='__main__':replay()
