from pathlib import Path
import sys,pickle,hashlib
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd
D=Path(__file__).resolve().parent
R=D.parent
sys.path.insert(0,str(R/'phase5'))
from feed import readhour,aligned,nday,load,protected,date,inside
from book import key
def write(x,name):
    pd.DataFrame(x).to_csv(D/(name+'.csv'),index=False,encoding='utf-8-sig',float_format='%.12g')
def old():
    a=pd.read_csv(R/'phase5/realizations.csv',dtype={'sym':str}).query("label=='steady'").copy()
    cal=pd.read_csv(R/'archive_market.csv').date.to_list()
    a['gap']=[cal.index(t)-cal.index(s) for s,t in zip(a.part,a.trim)]
    print('old',len(a),a.gap.median(),sum(a.gap==0),sum(a.gap<=2),sum(a.gap<5),flush=True)
    write(a,'prior')
def make():
    old();protected()
    f=pd.read_parquet(R/'phase5/feed.parquet')
    f=f[(f.t==0)&f['first']].drop_duplicates(['source','buy','sym'])
    fam=set(zip(f.source,f.sym))
    hashes=pd.read_csv(R/'phase4/hour_hash.csv',dtype={'sym':str}).set_index('sym').sha256.to_dict()
    for tag in ['archive','factor']:
        start=nday('2023-01-01' if tag=='archive' else '2024-01-01')
        files=sorted(p.stem for p in (R/tag).glob('*.npy'))
        def process(sym):
            x=load(tag,sym)
            d,o,h,l,c,v,raw=x
            if len(d)<85:return
            ma=pd.Series(c).rolling(20).mean().to_numpy()
            slow=pd.Series(c).rolling(60).mean().to_numpy()
            recent=pd.Series((h>=pd.Series(h).rolling(60).max()).astype(int)).rolling(20).max().to_numpy()
            p=pd.Series(l).rolling(5).min().to_numpy()
            candidates=np.flatnonzero((ma>slow)&(ma>np.roll(ma,5))&(recent==1)&(l<=ma)&(c>=ma)&(d>=start)&(d<nday('2026-12-11')))+1
            if not len(candidates) and (tag,sym) not in fam:return
            rawh=readhour(sym,nday('2026-12-11'))
            if rawh is None:return
            assert rawh[-1]==hashes[sym]
            a,ok,_,_=aligned(x,rawh,Counter())
            new=[]
            for i in candidates:
                if i>=len(c) or i<81 or not ok[i*4] or not ok[i*4-1]:continue
                P=p[i-1];s=a[i*4,3]
                if a[i*4,2]<P or s<=a[i*4-1,1] or s<=c[i-1] or not .03<=1-P/s<.05:continue
                if (np.abs(c[i-60:i]/c[i-61:i-1]-1)>.28).any():continue
                new.append(dict(sym=sym,buy=date(d[i]),d0=date(d[i-1]),pivot=P,ceiling=np.inf,hour_ret=s/c[i-1]-1))
            if not new and (tag,sym) not in fam:return
            j=max(0,np.searchsorted(d,start)-65)
            return sym,new,(x[:,j:].copy(),a.reshape(-1,4,5)[j:,:,:4].copy(),ma[j:].copy(),pd.Series(c).rolling(10).mean().to_numpy()[j:])
        rows=[]
        market=pd.read_csv(R/'phase4/market.csv').query('source==@tag').set_index('buy').morning
        with open(D/(tag+'.cache'),'wb') as stream,ThreadPoolExecutor(5) as pool:
            for k,res in enumerate(pool.map(process,files)):
                if not res:continue
                sym,new,data=res
                rows.extend(new)
                pickle.dump((sym,data),stream,protocol=5)
        b=pd.DataFrame(rows)
        b['morning']=b.buy.map(market)
        assert b.morning.notna().all()
        g=f[f.source==tag][b.columns].copy();g['kind']='base';b['kind']='extra'
        print(tag,len(g),len(b),sum(b.morning>=.4),flush=True)
        write(pd.concat([g,b],ignore_index=True),tag+'_plans')
if __name__=='__main__':make()
