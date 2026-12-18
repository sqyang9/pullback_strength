"""Point-in-time breadth and strict signals for archive/verified daily cache."""
import numpy as np
import pandas as pd
from pathlib import Path
import json,sys
D=Path(__file__).resolve().parent
S=D/'frozen'
def dates(a):
    return pd.to_datetime(np.asarray(a,dtype=int),unit='D').strftime('%Y-%m-%d').to_numpy()
def load(tag,sym):
    return np.load(D/tag/(sym+'.npy'),allow_pickle=False).T
def mean(a,n):
    return pd.Series(a).rolling(n).mean().to_numpy()
def scan(x):
    day,o,h,l,c,v,raw=x
    ph=np.roll(pd.Series(h).rolling(60).max().to_numpy(),1)
    ph[0]=np.nan
    ids=np.flatnonzero((c>ph)&(np.roll(c,1)<=np.roll(ph,1))&(np.arange(len(c))>=62))
    pc=np.roll(c,1)
    tr=np.maximum(h-l,np.maximum(abs(h-pc),abs(l-pc)))
    tr[0]=h[0]-l[0]
    atr=mean(tr,20)
    vol=mean(v,20)
    ok=(vol>0)&(atr>0)&(v<=vol*.75)&(tr<=atr*.70)&(mean(tr,5)<=atr*.85)
    bad=(c/pc<.72)|(c/pc>1.38)
    # Iterate in delay order, using no data beyond a proposed confirmation.
    active=ids[~(np.cumsum(bad)[ids]-np.cumsum(bad)[ids-61]).astype(bool)]
    for k in range(1,26):
        active=active[active+k<len(c)]
        if not len(active): break
        j=active+k
        active=active[(l[j]>=ph[active])&~bad[j]]
        j=active+k
        w=(c[j]-ph[active])/c[j]
        match=ok[j]&(c[j]<c[active])&(w>=.03)&(w<.05)
        for i in active[match]:
            yield int(i),int(i+k),ph[i]
        active=active[~match]

def build(tag):
    syms=sorted(p.stem for p in (D/tag).glob('*.npy'))
    end=pd.Timestamp('2026-12-12')
    start=pd.Timestamp('2009-01-01' if tag=='archive' else '2010-01-01')
    n=(end-start).days
    epoch=(start-pd.Timestamp('1970-01-01')).days
    up=np.zeros((n,5),dtype=np.int32)
    r60=np.full((n,len(syms)),np.nan,dtype=np.float32)
    rec=[]
    for col,sym in enumerate(syms):
        x=load(tag,sym)
        d,o,h,l,c,v,raw=x
        z=d.astype(int)-epoch
        assert z.min()>=0 and z.max()<n
        assert np.all(np.diff(d)>0) and np.all(c>0)
        a20=mean(c,20)
        a60=mean(c,60)
        up[z,0]+=1
        up[z[59:],1]+=1
        up[z[59:],2]+=(c[59:]>a20[59:])
        up[z[59:],3]+=(c[59:]>a60[59:])
        up[z[1:],4]+=(c[1:]>c[:-1])
        r60[z[60:],col]=c[60:]/c[:-60]-1
        for i,j,p in scan(x):
            rec.append((sym,int(d[i]),int(d[j]),i,j,p,c[i],c[j],c[j]/c[j-60]-1,
                        c[j]>a20[j]>a60[j],c[j]>c[j-1],v[j],raw[j]))
    idx=np.where(up[:,1]>=100)[0]
    market=pd.DataFrame(up[idx],columns=['files','eligible','m20','m60','up'])
    market['date']=dates(idx+epoch)
    market[['m20','m60']]=market[['m20','m60']].div(market.eligible,axis=0)
    market['up']=market.up/market.files
    valid=np.isfinite(r60).any(axis=1)[idx]
    market['med60']=np.nan
    market.loc[valid,'med60']=np.nanmedian(r60[idx[valid]],axis=1)
    market['improve']=market.m20>market.m20.shift(5)
    market.to_csv(D/(tag+'_market.csv'),index=False)
    ev=pd.DataFrame(rec,columns='sym d0 d1 i j pivot close_t0 entry ret60 trend rising vol price'.split())
    for name in ('d0','d1'): ev[name]=dates(ev[name])
    if tag=='archive':
        ref=pd.read_parquet(S/'signals_fixed.parquet').query('strict')
        k=['sym','d0','d1']
        both=ref[k+['pivot','entry']].merge(ev,on=k,how='left',validate='1:1',suffixes=('_ref',''))
        assert len(ref)==2290 and np.allclose(both.entry_ref,both.entry) and np.allclose(both.pivot_ref,both['pivot'])
        ev=both[ev.columns].copy()
    if tag=='factor':
        watch=json.loads((S/'watch_2026-12-11.json').read_text(encoding='utf8'))
        expect={(r['sym'],r['d0']) for r in watch['list'] if r['status']=='当日首次确认'}
        now=ev[ev.d1==watch['cut']]
        assert set(zip(now.sym,now.d0))==expect
    ev=ev.merge(market,left_on='d1',right_on='date',how='left',validate='m:1')
    ss=pd.read_parquet(S/'sector_strength.parquet')[['sector','date','rank_pct','is_strong']]
    ss.date=ss.date.dt.strftime('%Y-%m-%d')
    lookup=pd.read_parquet(S/'stock_sector.parquet')[['sector','code','sector_name']]
    ev=ev.merge(lookup,left_on='sym',right_on='code',how='left',validate='m:1')
    ev=ev.merge(ss,on=['date','sector'],how='left',validate='m:1')
    ev.to_parquet(D/(tag+'_events.parquet'),index=False)
    print(tag,len(syms),len(ev),ev.d1.min(),ev.d1.max(),market.tail(1).to_dict('records'),flush=True)
if __name__=='__main__':
    for t in sys.argv[1:] or ['archive','factor']: build(t)
