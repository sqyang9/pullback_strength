"""Independent first/second hour candidate feed. Never uses afternoon bars for a morning decision."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
D=Path(__file__).resolve().parent
R=D.parent
sys.path.insert(0,str(R/'phase4'))
from build4 import date,readhour,load,aligned,nday,inside,protected
from book import arrangement
def write(x,name):
    pd.DataFrame(x).to_csv(D/(name+'.csv'),index=False,encoding='utf-8-sig',float_format='%.12g')
def find(x,h,ok,match,start,end):
    days,o,hi,l,c,v,raw=x
    ph=np.roll(pd.Series(hi).rolling(60).max().to_numpy(),1)
    pc=np.roll(c,1)
    bad=np.cumsum((c/pc<.72)|(c/pc>1.38))
    ids=np.flatnonzero((c>ph/.97)&(pc<=np.roll(ph,1))&(np.arange(len(c))>=62)&(days>=start)&(days<end))
    for i in ids:
        if bad[i]!=bad[i-61]:continue
        p=ph[i]
        first=True
        for z in range(4*(i+1),min(len(h),4*(i+26))):
            b,t=divmod(z,4)
            if days[b]>end or not ok[z] or not ok[z-1] or h[z,2]<p:break
            if h[z,3]>h[z-1,1] and h[z,3]>h[z-1,3] and inside(h[z,3],p,c[i]):
                if t==0 or (t==1 and first):yield i,b,t,p,first
                first=False
                if t==0:break
            if t==3 and (not match[b] or l[b]<p):break
def load5(tag,sym):
    x=load(tag,sym)
    raw=readhour(sym,nday('2026-12-11'))
    h,ok,_,match=aligned(x,raw,Counter())
    return x,h,ok,match
def build():
    protected()
    markets=pd.read_csv(R/'phase4/market.csv')
    files={t:set(p.stem for p in (R/t).glob('*.npy')) for t in ['archive','factor']}
    hashes=pd.read_csv(R/'phase4/hour_hash.csv',dtype=str).set_index('sym').sha256.to_dict()
    names=sorted(set.union(*files.values()))
    rows=[]
    with ThreadPoolExecutor(4) as pool:
        for k in range(0,len(names),100):
            batch=names[k:k+100]
            for sym,raw in zip(batch,pool.map(lambda s:readhour(s,nday('2026-12-11')),batch)):
                if raw is None:continue
                assert raw[-1]==hashes[sym]
                for tag,ss in files.items():
                    if sym not in ss:continue
                    x=load(tag,sym)
                    h,ok,_,match=aligned(x,raw,Counter())
                    day,o,hi,lo,c,v,rc=x
                    start=nday('2023-01-01' if tag=='archive' else '2024-01-01')
                    for i,b,t,p,first in find(x,h,ok,match,start,nday('2026-12-11')):
                        s=h[4*b+t,3]
                        rows.append(dict(source=tag,sym=sym,d0=date(day[i]),buy=date(day[b]),i=i,b=b,t=t,first=first,
                          plan_width=1-p/s,confirm=s,pivot=p,ceiling=c[i],ret60=c[b-1]/c[b-61]-1,hour_ret=s/c[b-1]-1))
            if k%1500==0:print(k,len(rows),flush=True)
    d=pd.DataFrame(rows).merge(markets[['buy','source','morning','median_prev','deadline']],on=['source','buy'],how='left',validate='m:1')
    d['rs60']=d.ret60-d.median_prev
    d=d.sort_values(['source','buy','t','sym','d0']).reset_index(drop=True)
    assert d.morning.notna().all()
    a=d[(d.t==0)&d['first']].drop_duplicates(['source','buy','sym'])
    ref=pd.read_csv(R/'phase4/watch.csv',dtype={'sym':str})
    q=ref.merge(a,on=['source','buy','sym','d0'],validate='1:1')
    assert len(q)==len(ref)==len(a) and np.allclose(q.plan_width_x,q.plan_width_y)
    print('matches',len(q));print(d[d.buy<='2026-07-31'].groupby(['source','first','t']).size())
    d.to_parquet(D/'feed.parquet',index=False)
if __name__=='__main__':build()
