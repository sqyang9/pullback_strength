"""Independent breadth check using only the 10:30 bars and previous closes."""
import csv
from concurrent.futures import ThreadPoolExecutor
from audit import BASE,ROOT,HOURLY,read_bars,daynum,np,pd
with (BASE.parent/'plans.csv').open(encoding='utf-8-sig',newline='') as fh:
    data=pd.DataFrame(r for r in csv.DictReader(fh) if r['buy']<='2026-07-31')
meta={}
for key,g in data.groupby('source'):
    a=g[['buy','previous_day','covered','morning']].drop_duplicates().sort_values('buy')
    assert not a.buy.duplicated().any()
    a['up']=0;a['valid']=0
    meta[key]=(a,a.buy.map(daynum).values,a.previous_day.map(daynum).values,{p.stem for p in (ROOT/key).glob('*.npy')})

def calculate(sym):
    if not (HOURLY/('SH' if sym.startswith('6') else 'SZ')/(sym+'.parquet')).exists():return []
    raw_t,raw_b=read_bars(sym)
    out=[]
    for key,(a,days,prev,ids) in meta.items():
        if sym not in ids:continue
        daily=np.load(ROOT/key/(sym+'.npy'),allow_pickle=False)
        di=np.searchsorted(daily[:,0],days)
        ti=np.searchsorted(raw_t,days*1440+630)
        vi=np.flatnonzero((di>0)&(di<len(daily))&(ti<len(raw_t)))
        k=di[vi];t=ti[vi]
        ok=(days[vi]==daily[k,0])&(prev[vi]==daily[k-1,0])&(raw_t[t]==days[vi]*1440+630)
        vi=vi[ok];k=k[ok];t=t[ok]
        quotes=raw_b[t]*(daily[k,4]/daily[k,6])[:,None]
        v=np.isfinite(quotes).all(1)&(quotes[:,1]>=quotes[:,2])&(quotes[:,2]>0)&(abs(quotes[:,0]-daily[k,1])<=.001*daily[k,1])
        out.append((key,vi[v],quotes[v,3]>daily[k[v]-1,4]))
    return out

counts={key:np.zeros((len(u[0]),2),dtype=int) for key,u in meta.items()}
with ThreadPoolExecutor(4) as tp:
    for rows in tp.map(calculate,sorted(set.union(*(v[3] for v in meta.values())))):
        for key,index,is_up in rows:
            counts[key][index,0]+=1;counts[key][index,1]+=is_up
checks=[]
for key,(a,*_) in meta.items():
    a['valid'],a['up']=counts[key].T
    a['source']=key
    a['diff_n']=a.valid-a.covered.astype(int)
    a['diff_ratio']=a.up/a.valid-a.morning.astype(float)
    print(key,len(a),'days','max count error',a.diff_n.abs().max(),'max fraction error',a.diff_ratio.abs().max())
    checks.append(a)
df=pd.concat(checks,ignore_index=True)
df.to_csv(BASE/'breadth.csv',index=False,encoding='utf-8-sig')
assert (df.diff_n==0).all() and (df.diff_ratio.abs()<1e-9).all()
