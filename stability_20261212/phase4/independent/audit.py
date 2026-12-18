"""Independent audit from frozen daily arrays and unadjusted hourly quotes. Run with -B."""
from pathlib import Path
from datetime import date,timedelta
import argparse,json,hashlib,csv
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from collections import Counter
BASE=Path(__file__).resolve().parent
ROOT=BASE.parents[1]
HOURLY=ROOT.parents[2]/'kdata/parquet/hour/none'
OHLC=['open','high','low','close']
epoch=date(1970,1,1)
def iso(x):
    return (epoch+timedelta(days=int(x))).isoformat()
def daynum(s):
    return (date.fromisoformat(str(s)[:10])-epoch).days
def in_range(price,p,limit):
    return np.isfinite(price) and price>0 and .03-1e-12<=(price-p)/price<.05-1e-12 and price<limit-1e-12

def read_bars(sym):
    path=HOURLY/('SH' if sym.startswith('6') else 'SZ')/(sym+'.parquet')
    # Read raw stamps; duplicates are unusable, never silently favor a later duplicate.
    table=pq.read_table(path,columns=['datetime',*OHLC],use_threads=False)
    stamp=table['datetime'].to_numpy().astype('datetime64[m]').astype('int64')
    values=np.column_stack([table[k].to_numpy() for k in OHLC])
    tt,ix,counts=np.unique(stamp,return_index=True,return_counts=True)
    return tt[counts==1],values[ix[counts==1]]
def hourly_window(quotes,daily):
    t,v=quotes
    clocks=(daily[:,0,None].astype(np.int64)*1440+np.array([630,690,840,900])).reshape(-1)
    a=np.full((len(clocks),4),np.nan)
    idx=np.searchsorted(t,clocks)
    valid=(idx<len(t))&(t[idx.clip(max=len(t)-1)]==clocks)
    a[valid]=v[idx[valid]]
    a=a.reshape(-1,4,4)
    a*=(daily[:,4]/daily[:,6])[:,None,None]
    a[~(abs(a[:,0,0]-daily[:,1])<=.001*daily[:,1])]=np.nan
    return a

def first_confirm(d,h,i,b,p):
    # Never consult the 2nd through 4th bars of the decision date here.
    if b<=i or b-i>25:raise ValueError('window')
    if d[i,4]<=p/.97 or d[i-1,4]>d[i-61:i-1,2].max():raise ValueError('breakout')
    r=d[i-60:i+1,4]/d[i-61:i,4]
    if (r<.72).any() or (r>1.38).any():raise ValueError('bad_adj')
    prev=h[i,3]
    for k in range(i+1,b+1):
        for m,bar in enumerate(h[k,:1 if k==b else 4]):
            if not np.isfinite([prev,bar]).all() or min(prev[2],bar[2])<=0 or prev[1]<prev[2] or bar[1]<bar[2]:
                raise ValueError('bad_hour')
            if bar[2]<p:raise ValueError('prebuy_breach')
            if bar[3]>max(prev[1],prev[3]) and in_range(bar[3],p,d[i,4]):
                if (k,m)!=(b,0):raise ValueError('not_first_F')
                return bar[3]
            prev=bar
        if k<b:
            hv=h[k]
            agg=np.array([hv[:,1].max(),hv[:,2].min(),hv[3,3]])
            if d[k,3]<p or (abs(agg-d[k,2:5])>.001*d[k,2:5]).any():raise ValueError('prior_day')
    raise ValueError('no_1030_trigger')

def settle(d,h,b,p,e,mode):
    # Ledger records actual fractions and gross sale prices; fee paid once per entry.
    hourly=(mode=='H')
    target=e+(1 if hourly else 2)*(e-p)
    share=2/3 if hourly else .5
    trail=.85 if hourly else .92
    ledger=[]
    worst=p;best=e;waiting=False;fallbacks=0
    for k in range(b,len(d)):
        day,op,hi,lo,cl,vol,_=d[k]
        locked=vol<=0 or (hi<=lo and cl<d[k-1,4])
        final=None
        if waiting:
            if locked:continue
            final=op
        else:
            for slot in (range(1 if k==b else 0,4) if hourly else [3]):
                fallback=False
                if hourly:
                    bo,bh,bl,bc=h[k,slot]
                    fallback=not np.isfinite([bo,bh,bl,bc]).all()
                    if fallback:
                        fallbacks+=1;bo,bh,bl=op,hi,lo
                else:
                    bo,bh,bl=op,hi,lo
                    if k==b and np.isfinite(h[b,1:,2]).all():
                        bl=h[b,1:,2].min()
                if bl<worst:
                    if k==b or locked:waiting=True
                    else:final=min(bo,worst)
                    break
                if k>=b+60 and (slot==3 or fallback):
                    if locked:waiting=True
                    else:final=cl
                    break
                if k>b and not ledger and bh>=target and (slot==0 or not fallback):
                    ledger.append((share,target))
                if fallback:break
        if final is not None:
            assert k>b
            ledger.append((1-sum(q for q,px in ledger), final))
            sale=sum(q*px for q,px in ledger)
            return iso(day),(.999*sale-e-.002*e)/(e-p),fallbacks
        best=max(best,cl)
        worst=max(p,best*trail)
    return None,np.nan,fallbacks

def old_sample():
    a=pd.read_csv(ROOT/'phase3/morning_trades.csv',dtype={'sym':str})
    z=a[a['style']=='H'].copy()
    z=z.rename(columns={'sell':'sell_H','net':'net_H'})
    y=a.loc[a['style']=='daily',['sym','source','d0','buy','sell','net']].rename(columns={'net':'net_J','sell':'sell_J'})
    w=z.merge(y,on=['sym','source','d0','buy'],validate='1:1')
    w['fill']=True
    return w

def run():
    parser=argparse.ArgumentParser()
    parser.add_argument('--smoke',action='store_true',help='check independently against phase 3 H/J trades')
    parser.add_argument('--through',default='2026-07-31',help='inclusive buy date. Test holdout only after freeze.')
    parser.add_argument('--limit',type=int,default=0,help='per source, year and fill bucket. Zero checks every plan.')
    args=parser.parse_args()
    path=BASE.parent/'plans.csv'
    if args.smoke:
        f=old_sample()
    else:
        with path.open(encoding='utf-8-sig',newline='') as fp:
            f=pd.DataFrame(r for r in csv.DictReader(fp) if r['buy']<=args.through)
    f['sym']=f.sym.str.zfill(6)
    f['fill']=f['fill'].astype(str).str.lower().isin(['1','1.0','true','fill','filled'])
    f['bucket']=f.buy.astype(str).str[:4]
    n_all=len(f)
    repeats=int(f.duplicated(['source','sym','buy']).sum())
    if args.limit:f=f.sample(frac=1,random_state=20261213).groupby(['source','bucket','fill']).head(args.limit)
    issues=[];checks=Counter();maxerr={};detail=[];samples=Counter()
    markets={}
    for source in f.source.unique():
        m=pd.read_csv(ROOT/(source+'_market.csv')).set_index('date')
        markets[source]=m.shift(1)
    for sym,group in f.groupby('sym'):
        raw=read_bars(sym)
        for src,g in group.groupby('source'):
            d=np.load(ROOT/src/(sym+'.npy'),allow_pickle=False)
            h=hourly_window(raw,d)
            for r in g.itertuples():
                ident=dict(source=src,sym=sym,d0=r.d0,buy=r.buy)
                def issue(name,expected,reported):
                    issues.append(dict(**ident,field=name,expected=str(expected),reported=str(reported)))
                def check(name,v,tol=2e-7):
                    if not hasattr(r,name):return
                    w=getattr(r,name)
                    if pd.isna(w) and pd.isna(v):return
                    checks[name]+=1
                    if isinstance(v,str) or isinstance(v,bool):
                        if str(w)[:10]!=str(v):issue(name,v,w)
                    else:
                        error=abs(float(w)-v)
                        if not np.isfinite(error) or error>tol:issue(name,v,w)
                        else:maxerr[name]=max(maxerr.get(name,0),float(error))
                i,b=np.searchsorted(d[:,0],[daynum(r.d0),daynum(r.buy)])
                if i<62 or b>=len(d) or iso(d[i,0])!=r.d0 or iso(d[b,0])!=r.buy:
                    issue('date',r.d0,r.buy);continue
                p=d[i-60:i,2].max()
                try:cl=first_confirm(d,h,i,b,p)
                except ValueError as exc:
                    issue('trigger','F at 10:30',exc);continue
                samples[f'{src}_trigger']+=1
                check('plan_width',1-p/cl)
                check('pivot',p)
                check('ceiling',d[i,4])
                check('confirm',cl)
                check('last_hour_high',h[b-1,3,1])
                check('m20_prev',markets[src].at[r.buy,'m20'])
                check('hour_ret',cl/d[b-1,4]-1)
                check('rs60',d[b-1,4]/d[b-61,4]-1-markets[src].at[r.buy,'med60'])
                candidates=dict(**ident,close_over_previous=cl/d[b-1,4]-1,close_over_open=cl/h[b,0,0]-1,
                    return60=d[b-1,4]/d[b-61,4]-1,prev_med60=markets[src].at[r.buy,'med60'],
                    input_rs60=getattr(r,'rs60',None),input_ret=getattr(r,'hour_ret',None))
                detail.append(candidates)
                op=h[b,1,0];e=op*1.001
                expect=bool(in_range(op,p,d[i,4]) and in_range(e,p,d[i,4]))
                check('fill',expect)
                if expect and r.fill:
                    check('price',e)
                    check('width',1-p/e)
                    for mode in ['H','J']:
                        date_out,net,missing=settle(d,h,b,p,e,mode)
                        if date_out is None:
                            issue('unresolved_'+mode,'must have exit',r.buy);continue
                        samples[f'{src}_exit_{mode}']+=1
                        samples[f'{src}_fallback_{mode}']+=int(missing>0)
                        check('sell_'+mode,date_out)
                        check('net_'+mode,net)
    summary=dict(input='smoke' if args.smoke else 'plans.csv',available=n_all,checked=len(f),duplicates_before_sample=repeats,
                 counts=dict(samples),tests=dict(checks),largest_error=maxerr,issues=len(issues),issue_types=dict(Counter(v['field'] for v in issues)))
    print(json.dumps(summary,ensure_ascii=False,indent=2))
    if not args.smoke:
        summary['through']=args.through
        summary['sha256']=hashlib.sha256(path.read_bytes()).hexdigest()
        pd.DataFrame(detail).to_csv(BASE/'features.csv',encoding='utf-8-sig',index=False)
        pd.DataFrame(issues,columns=['source','sym','d0','buy','field','expected','reported']).to_csv(BASE/'differences.csv',encoding='utf-8-sig',index=False)
        (BASE/'audit.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf8')
    if issues:print(issues[:3]);raise SystemExit(1)
if __name__=='__main__':run()
