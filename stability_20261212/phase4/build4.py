"""Research-only. Build first-hour watchlists and separately attach forward outcomes."""
from pathlib import Path
import sys,hashlib,json
from collections import Counter,defaultdict
from concurrent.futures import ThreadPoolExecutor
import pandas as pd
import numpy as np
D=Path(__file__).resolve().parent
ROOT=D.parent
P3=ROOT/'phase3'
sys.path.insert(0,str(P3))
from replay import readhour,aligned,sell,nday,inside,load
from hour_exit import calc
from inputs import protected
TAGS=['archive','factor']
def date(day):return str(np.datetime64(int(day),'D'))
def write(f,name):
    f.to_csv(D/(name+'.csv'),index=False,encoding='utf-8-sig',float_format='%.12g')
def signals(x,bars,good,matched,start):
    # F: first permitted bar is the only opportunity. An earlier nonmorning bar disqualifies the setup.
    d,o,h,l,c,v,rc=x
    ph=np.roll(pd.Series(h).rolling(60).max().to_numpy(),1)
    pc=np.roll(c,1)
    bad=np.cumsum((c/pc<.72)|(c/pc>1.38))
    ids=np.flatnonzero((c>ph)&(pc<=np.roll(ph,1))&(np.arange(len(c))>=62)&(d>=start)&(c>ph/.97))
    bh,bl,bc=bars[:,1],bars[:,2],bars[:,3]
    for i in ids:
        if bad[i]!=bad[i-61]:continue
        p=ph[i]
        for z in range(4*(i+1),min(len(bars),4*(i+26))):
            if not good[z] or not good[z-1] or bl[z]<p:break
            if bc[z]>bc[z-1] and bc[z]>bh[z-1] and inside(bc[z],p,c[i]):
                if z%4==0:yield i,z//4,p
                break
            if z%4==3 and (not matched[z//4] or l[z//4]<p):break
def forward(x,b,bars,p,ceiling,through,delay=False,slip=.001):
    day,o,h,l,c,v,rc=x
    end=b+60
    m=2 if delay else 1
    op=bars[4*b+m,0]
    reason='fill'
    if not np.isfinite(op):reason='missing'
    elif delay and (not np.isfinite(bars[4*b+1,2]) or bars[4*b+1,2]<p):reason='breach'
    elif not inside(op,p,ceiling):reason='outside'
    elif not inside(op*(1+slip),p,ceiling):reason='slippage'
    e=op*(1+slip)
    r=dict(fill=int(reason=='fill'),status=reason,price=e,quote=op,quote_width=1-p/e if e>0 else np.nan)
    for style in ('H','J'):
        if reason!='fill':
            r.update({'net_'+style:0.,'sell_'+style:'','why_'+style:reason,'partial_'+style:False})
            continue
        if day[b]>through:
            r.update({'net_'+style:np.nan,'sell_'+style:'','why_'+style:'incomplete','partial_'+style:False})
            continue
        try:
            if style=='H':
                u,y,why,missing,left=calc(x,b,end,m,p,e,bars,'H')
                partial=left<1
                r['fallback']=missing
            else:
                # No pre-entry low below P is admissible. Use post-entry range alone when available.
                low=bars[4*b+m:4*b+4,2]
                low=low.min() if np.isfinite(low).all() else l[b]
                u,_,why,part,px=sell(x,b,end,p,e,'combo',low)
                y=px/.999
                partial=part>=0
            val=(y*(1-slip)-1.002*e)/(e-p)
            assert u>b
            r.update({'net_'+style:val,'sell_'+style:date(day[u]),'why_'+style:why,'partial_'+style:partial})
        except (ValueError,RuntimeError):
            r.update({'net_'+style:np.nan,'sell_'+style:'','why_'+style:'incomplete','partial_'+style:False})
    return r
def main():
    protected()
    pools={};breadth={};markets=[];stats={t:Counter() for t in TAGS}
    records=[]; hashes=[]
    prev_hash=pd.read_csv(P3/'hour_hash.csv',dtype=str).set_index('sym').sha256.to_dict()
    for tag in TAGS:
        market=pd.read_csv(ROOT/(tag+'_market.csv'))
        ds=pd.to_datetime(market.date).to_numpy().astype('datetime64[D]').astype(int)
        cutoff=ds[-61]
        market['m20_prev']=market.m20.shift(1)
        market['median_prev']=market.med60.shift(1)
        market['source']=tag
        market['deadline']=date(cutoff)
        market['previous_day']=market.date.shift(1)
        markets.append(market[['source','date','previous_day','m20_prev','median_prev','deadline']])
        pools[tag]=set(p.stem for p in (ROOT/tag).glob('*.npy')),ds,cutoff
        breadth[tag]=np.zeros((len(ds),2),dtype=np.int64)
    symbols=sorted(set.union(*(t[0] for t in pools.values())))
    with ThreadPoolExecutor(4) as pool:
        for k in range(0,len(symbols),100):
            ids=symbols[k:k+100]
            for sym,raw in zip(ids,pool.map(lambda s:readhour(s,nday('2026-12-11')),ids)):
                if raw is not None:
                    hashes.append((sym,raw[-1]))
                    if sym in prev_hash:assert raw[-1]==prev_hash[sym],sym
                for tag in TAGS:
                    poolset,calendar,cutoff=pools[tag]
                    if sym not in poolset:continue
                    x=load(tag,sym)
                    day,o,h,l,c,v,rc=x
                    bars,good,dry,matched=aligned(x,raw,stats[tag])
                    start=nday('2023-01-01' if tag=='archive' else '2024-01-01')
                    loc=np.flatnonzero(good[::4]&(day>=start)&(np.arange(len(day))>=1))
                    ix=np.searchsorted(calendar,day[loc])
                    valid=(ix<len(calendar))&(ix>0)
                    loc=loc[valid];ix=ix[valid]
                    valid=(calendar[ix]==day[loc])&(calendar[ix-1]==day[loc-1])
                    loc=loc[valid];ix=ix[valid]
                    breadth[tag][ix,0]+=1
                    breadth[tag][ix,1]+=(bars[4*loc,3]>c[loc-1])
                    for i,b,p in signals(x,bars,good,matched,start):
                        z=b*4
                        s=bars[z,3]
                        r=dict(source=tag,sym=sym,d0=date(day[i]),buy=date(day[b]),plan_width=1-p/s,
                               ret60=c[b-1]/c[b-61]-1,hour_ret=s/c[b-1]-1,pivot=p,ceiling=c[i],confirm=s,
                               last_hour_high=bars[z-1,1],factor=c[b]/rc[b],signal_day=b-i,
                               adjusted_today=abs((c[b]/rc[b])/(c[b-1]/rc[b-1])-1)>1.e-6)
                        for name,settings in [('',{}),('late_',{'delay':True}),('slip_',{'slip':.002})]:
                            r.update({name+t:w for t,w in forward(x,b,bars,p,c[i],cutoff,**settings).items()})
                        records.append(r)
            if k%1000==0:print('scanned',k,len(records),flush=True)
    for tag,market in zip(TAGS,markets):
        n,up=breadth[tag].T
        market['covered']=n
        market['morning']=np.divide(up,n,out=np.full(len(n),np.nan),where=n>0)
    market=pd.concat(markets,ignore_index=True).rename(columns={'date':'buy'})
    raw=pd.DataFrame(records).sort_values(['source','buy','sym','d0'])
    d=raw.drop_duplicates(['source','sym','buy'],keep='first').merge(market,on=['source','buy'],how='left',validate='m:1')
    d['rs60']=d.ret60-d.median_prev
    assert not d[['rs60','plan_width','hour_ret','m20_prev','morning']].isna().any().any()
    assert d.covered.min()>500
    d['mature']=d.buy<=d.deadline
    cols='source sym buy d0 plan_width rs60 hour_ret previous_day m20_prev morning covered confirm pivot ceiling factor last_hour_high signal_day adjusted_today'.split()
    write(d[cols],'watch')
    write(d[d.mature],'plans')
    write(market[market.covered>0],'market')
    write(pd.DataFrame(hashes,columns=['sym','sha256']),'hour_hash')
    old=pd.read_csv(P3/'density_signals.csv',dtype={'sym':str})
    a=old[old.source=='archive'].merge(d,on=['source','buy','sym','d0'],how='left',suffixes=('_old',''),validate='1:1')
    assert len(a)==947 and np.allclose(a.plan_width,a.plan_width_old,atol=1e-8)
    print('plan match',len(a),'fill change',sum(a.fill_old!=a.fill),'baseline H matches',np.isclose(a.net,a.net_H,atol=1.e-6).sum(),flush=True)
    print('duplicates',len(raw)-len(d))
    for t,u in d.groupby('source'):
        print(t,u.deadline.iloc[0],len(u),u.mature.sum(),u[u.mature].status.value_counts().to_dict(),u[u.mature].why_H.eq('incomplete').sum(),flush=True)
    (D/'audit.json').write_text(json.dumps(stats,indent=2,default=int))
if __name__=='__main__':main()
