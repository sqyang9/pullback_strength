"""Daily ablation study on frozen files only. Run with -B."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
D=Path(__file__).resolve().parent
ROOT=D.parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'phase2')]
from signals import load,mean
from simulate import simulate,inside
from replay import allocate
from stats import streak,bounds

def setups(x):
    day,o,h,l,c,v,raw=x
    ph=np.roll(pd.Series(h).rolling(60).max().to_numpy(),1)
    ph[0]=np.nan
    pc=np.roll(c,1)
    tr=np.maximum(h-l,np.maximum(abs(h-pc),abs(l-pc)))
    tr[0]=h[0]-l[0]
    atr=mean(tr,20); vol=mean(v,20)
    broad=(atr>0)&(mean(tr,5)<=.85*atr)
    narrow=broad&(tr<=.70*atr)
    strict=narrow&(vol>0)&(v<=.75*vol)
    bad=np.cumsum((c/pc<.72)|(c/pc>1.38))
    idx=np.flatnonzero((c>ph)&(pc<=np.roll(ph,1))&(np.arange(len(c))>=62)&(day>=np.datetime64('2015-01-01','D').astype(int)))
    idx=idx[bad[idx]==bad[idx-61]]
    for i in idx:
        p=ph[i]
        wait=7
        for j in range(i+1,min(i+26,len(c))):
            if bad[j]!=bad[i] or l[j]<p:break
            w=(c[j]-p)/c[j]
            if not(c[j]<c[i] and .03<=w<.05):continue
            for key,flag,ok in (('strict',1,strict[j]),('range',2,narrow[j]),('rise',4,broad[j] and c[j]>pc[j])):
                if wait&flag and ok:
                    yield key,i,j,p
                    wait-=flag
            if not wait:break

def build():
    calendar=pd.read_csv(ROOT/'archive_market.csv').date.tolist()
    nxt=dict(zip(calendar,calendar[1:]))
    rec=[]
    for n,path in enumerate(sorted((ROOT/'archive').glob('*.npy')),1):
        x=load('archive',path.stem)
        day,o,h,l,c,v,raw=x
        ds=None
        for key,i,j,p in setups(x):
            if ds is None:ds=day.astype(int).astype('datetime64[D]').astype(str)
            if not '2016'<=ds[j]<='2026-07-31':continue
            b=j+1;buy=nxt[ds[j]]
            state='fill'
            if b>=len(ds) or ds[b]!=buy:state='no_next_bar'
            elif not inside(o[b],p,c[i]):state='outside'
            elif not inside(o[b]*1.001,p,c[i]):state='slippage'
            elif j+60>=len(ds):state='censored'
            for mode in ('base','combo'):
                item=dict(variant=key,exit_mode=mode,sym=path.stem,d0=ds[i],d1=ds[j],buy=buy,stop=p,ceiling=c[i],status=state)
                if state=='fill':
                    old=o[b]
                    try:
                        o[b]=old*1.001
                        q=simulate(x,b,j+60,p,mode)
                    finally:o[b]=old
                    net=q['gross']-.002*q['fee']-.001*(q['gross']+q['fee'])
                    item.update(sell=ds[q['sell']],price=q['open_price'],width=q['width'],net=net,cost40=net-.002*q['fee'],delay=q['delay'],reason=q['reason'])
                rec.append(item)
        if n%1000==0:print('stocks',n,'rows',len(rec),flush=True)
    raw=pd.DataFrame(rec)
    print(raw.groupby(['variant','exit_mode','status']).size().unstack(fill_value=0),flush=True)
    df=pd.concat([allocate(g) for _,g in raw.groupby(['variant','exit_mode'])],ignore_index=True)
    df=df[df.d1>='2017'].copy()
    assert not (df.status=='censored').any(),df[df.status=='censored']
    f=df[df.status=='fill']
    assert f.width.between(.03-1e-12,.05-1e-12,inclusive='left').all()
    assert (f.price<f.ceiling).all() and (f.sell>f.buy).all()
    for _,u in f.groupby(['variant','exit_mode','sym']):
        q=u.sort_values('buy')
        assert (q.buy.values[1:]>q.sell.values[:-1]).all()
    ref=pd.read_csv(ROOT/'phase2/archive_orders.csv',dtype={'sym':str})
    r=ref[(ref.scenario=='slip')&(ref.rule=='base')&(ref.d1>='2017')&(ref['fill']==1)]
    b=f.query("variant=='strict' and exit_mode=='base'")
    cmp=r.merge(b,on=['sym','d0','d1','buy','sell'],validate='1:1')
    print('strict ref',len(r),len(b),len(cmp),flush=True)
    assert len(r)==len(b)==len(cmp)==1105 and np.allclose(cmp.net_x,cmp.net_y)
    df.to_csv(D/'orders.csv',encoding='utf-8-sig',index=False)
    return df

def summarize(d):
    summary=[]; month=[]; year=[]
    for (key,mode),u in d.groupby(['variant','exit_mode']):
        meta=dict(variant=key,exit_mode=mode)
        v=u[u['fill']==1].sort_values(['sell','sym','buy'])
        for y,g in v.groupby(v.buy.str[:4]):
            year.append(dict(**meta,year=y,n=len(g),win=(g.net>0).mean(),wins=(g.net>0).sum(),net=g.net.sum(),avg=g.net.mean(),streak=streak(g.net),avg40=g.cost40.mean()))
        for start in ('2017','2023'):
            full=u[u.d1>=start]
            a=v[v.d1>=start]
            cal=pd.period_range(start+'-01','2026-07',freq='M').astype(str)
            mo=a[a.buy<'2026-08'].groupby(a.buy.str[:7]).agg(n=('net','size'),wins=('net',lambda z:(z>0).sum()),net=('net','sum'),days=('buy','nunique')).reindex(cal,fill_value=0)
            if start=='2017':
                for m,row in mo.iterrows():month.append(dict(**meta,month=m,**row.to_dict()))
            for ex in (False,True):
                z=a[~a.buy.str.startswith('2025')] if ex else a
                ms=mo[~mo.index.str.startswith('2025')] if ex else mo
                ys=z.groupby(z.buy.str[:4]).net.sum()
                lo,hi=bounds(full,'buy','net','fill',3) if not ex else (np.nan,np.nan)
                summary.append(dict(**meta,start=start,ex25=ex,n=len(z),wins=(z.net>0).sum(),win=(z.net>0).mean(),net=z.net.sum(),avg=z.net.mean(),avg40=z.cost40.mean(),streak=streak(z.net),pos_yrs=(ys>0).sum(),big=(z.net>=3).sum(),median_month=ms.n.median(),median_days=ms.days.median(),median_wins=ms.wins.median(),zero_months=(ms.n==0).sum(),no_winner=(ms.wins==0).sum(),months=len(ms),lo=lo,hi=hi))
    for name,data in [('annual',year),('monthly',month),('summary',summary)]:
        df=pd.DataFrame(data)
        df.to_csv(D/(name+'.csv'),encoding='utf-8-sig',index=False,float_format='%.8f')
    print(df.round(3).to_string(index=False))

if __name__=='__main__':
    summarize(build())
