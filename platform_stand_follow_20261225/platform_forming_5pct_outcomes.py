#!/usr/bin/env python3
"""Trade outcomes for every panel row width<0.10 (next-open entry).
Gross R stored; fee deducted in analysis as fee/entry_width."""
import os, sys, glob
import numpy as np, pandas as pd
from multiprocessing import Pool
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "daily"))
import signals as S
BASE=os.path.dirname(os.path.abspath(__file__))
PANEL=None
def init(panel_by_sym):
    global PANEL; PANEL=panel_by_sym

def outcomes_for(df, rows):
    o,h,l,c=(df[k].values.astype(float) for k in ["open","high","low","close"])
    dates=df.date.values; n=len(df); out=[]
    for r in rows:
        d=int(r['d']); piv=float(r['pivot']); e=d+1
        base=dict(sym=r['sym'],t0=int(r['t0']),d=d)
        if e>=n:
            out.append(base); continue
        entry=float(o[e])
        if entry<=piv:
            base.update(entry=entry,entry_width=(entry-piv)/entry if entry>0 else np.nan,
                        entry_below_pivot=True)
            out.append(base); continue
        ew=(entry-piv)/entry
        base.update(entry=entry,entry_width=ew,entry_below_pivot=False,
                    entry_gap=float(entry/c[d]-1),
                    entry_limitup=bool(entry/c[d]-1>=0.095),
                    entry_date=pd.Timestamp(dates[e]))
        # fixed-horizon close returns from entry
        for k in (5,10,20,60):
            j=min(e+k-1,n-1)
            base[f'ret{k}']=float(c[j]/entry-1)
            base[f'mfe{k}']=float(h[e:j+1].max()/entry-1)
            base[f'mae{k}']=float(l[e:j+1].min()/entry-1)
        # A: pivot stop intraday + 15% trail on highest close, 60d (existing caliber)
        # B: same, 20d. C: close<pivot exit next open (+trail intraday), 60d
        # D: +10% target vs pivot stop first touch, 20d expiry
        for name,horizon in [('a60',60),('b20',20)]:
            end=min(e+horizon-1,n-1); maxc=entry; exit_i=end; exit_p=float(c[end]); reason='expiry'
            for i in range(e,end+1):
                if i>e:
                    protect=max(piv,0.85*maxc)
                    if l[i]<=protect:
                        exit_i=i; exit_p=float(o[i]) if o[i]<protect else float(protect)
                        reason='stop' if protect==piv else 'trail'; break
                    maxc=max(maxc,float(c[i]))
                else:
                    # entry day: T+1 cannot sell; existing caliber also skips protect on e
                    maxc=max(maxc,float(c[i]))
            base[f'r_{name}']=float((exit_p-entry)/(entry-piv))
            base[f'hold_{name}']=int(exit_i-e); base[f'exit_{name}']=reason
        # C close-confirm stop
        end=min(e+59,n-1); maxc=entry; exit_i=end; exit_p=float(c[end]); reason='expiry'
        for i in range(e,end+1):
            if i>e and 0.85*maxc>piv and l[i]<=0.85*maxc:
                exit_i=i; prot=0.85*maxc
                exit_p=float(o[i]) if o[i]<prot else float(prot); reason='trail'; break
            maxc=max(maxc,float(c[i]))
            if i>e and c[i]<=piv:
                if i+1<n:
                    exit_i=i+1; exit_p=float(o[i+1])
                else:
                    exit_i=i; exit_p=float(c[i])
                reason='close_stop'; break
        base['r_c60']=float((exit_p-entry)/(entry-piv)); base['hold_c60']=int(exit_i-e); base['exit_c60']=reason
        # D target/stop
        end=min(e+19,n-1); res='expiry'; exit_p=float(c[end]); exit_i=end
        for i in range(e,end+1):
            if i==e: continue  # T+1
            if l[i]<=piv:
                exit_i=i; exit_p=float(o[i]) if o[i]<piv else piv; res='stop'; break
            if h[i]>=entry*1.10:
                exit_i=i; exit_p=entry*1.10; res='target'; break
        base['r_d20']=float((exit_p-entry)/(entry-piv)); base['hold_d20']=int(exit_i-e); base['exit_d20']=res
        base['touch10_first']=bool(res=='target')
        out.append(base)
    return out

def work(sym):
    rows=PANEL.get(sym)
    if not rows: return []
    raw,fac=S.load_raw(os.path.join(BASE,"data",sym+".pkl"))
    if raw is None: return []
    df=S.qfq_df(raw,fac,200)
    if df is None: return []
    return outcomes_for(df,rows)

def main():
    panel=pd.read_csv(os.path.join(BASE,"platform_forming_panel.csv.gz"),parse_dates=["date","t0_date"])
    sub=panel[panel.width<0.10].copy()
    print("panel",panel.shape,"width<10%",sub.shape,flush=True)
    by={}
    for sym,g in sub.groupby("sym"):
        by[sym]=g[["sym","t0","d","pivot"]].to_dict("records")
    all_out=[]
    with Pool(4,initializer=init,initargs=(by,)) as pool:
        for i,out in enumerate(pool.imap_unordered(work,list(by.keys()),chunksize=20)):
            all_out+=out
            if i%1000==0: print(i,len(all_out),flush=True)
    oc=pd.DataFrame(all_out)
    merged=sub.merge(oc,on=["sym","t0","d"],how="left")
    merged.to_csv(os.path.join(BASE,"platform_forming_panel_outcomes.csv.gz"),index=False,compression="gzip")
    print(merged.shape)
    print(merged[["entry_width","r_a60","r_b20","r_c60","r_d20"]].describe(percentiles=[.1,.5,.9]))
if __name__=="__main__":
    main()
