#!/usr/bin/env python3
"""Rescan candidate pool with wider parameters for expansion frontier.
Own code, Sina data in data/. Windows 40/60/90/120, width [2%,8%),
plus weekly version and short-mirror (breakdown) version at w=60.
Stores every (t0,t1) candidate row with filter metrics + outcomes so
filter relaxation can be evaluated offline with first-confirmation dedup.
"""
import os, glob
import numpy as np, pandas as pd
from replicate import load_stock, BASE, DATA

def rolling_prior_max(x, w):
    return pd.Series(x).shift(1).rolling(w).max().values
def rolling_prior_min(x, w):
    return pd.Series(x).shift(1).rolling(w).min().values
def rmean(x, w):
    return pd.Series(x).rolling(w).mean().values

def sim_long(o,h,l,c,t1,E,P,hold=60):
    maxc=E
    for i in range(t1+1, min(t1+hold+1, len(c))):
        protect=max(P,0.85*maxc)
        if l[i]<=protect:
            exitp=o[i] if o[i]<protect else protect
            return (exitp-E)/(E-P)
        maxc=max(maxc,c[i])
    return (c[min(t1+hold,len(c)-1)]-E)/(E-P)

def sim_short(o,h,l,c,t1,E,P,hold=60):
    minc=E
    for i in range(t1+1, min(t1+hold+1, len(c))):
        protect=min(P,1.15*minc)
        if h[i]>=protect:
            exitp=o[i] if o[i]>protect else protect
            return (E-exitp)/(P-E)
        minc=min(minc,c[i])
    return (E-c[min(t1+hold,len(c)-1)])/(P-E)

def scan(df, sym, windows=(40,60,90,120), weekly=False, short=False):
    o,h,l,c,v=(df[k].values for k in ["open","high","low","close","volume"])
    dates=df["date"].values; n=len(df)
    if n<200: return []
    prev_c=np.roll(c,1); prev_c[0]=c[0]
    tr=np.maximum(h-l,np.maximum(np.abs(h-prev_c),np.abs(l-prev_c)))/prev_c
    vol3=rmean(v,3); tr5=rmean(tr,5); tr20=rmean(tr,20)
    ma60=rmean(c,60)
    rets=np.zeros(n); rets[1:]=c[1:]/c[:-1]-1
    nlim20=pd.Series((rets>0.095).astype(float)).rolling(20).sum().values
    # platform features always on 60-bar basis (weekly: 12-bar basis handled by caller scaling)
    bw=12 if weekly else 60
    box_hi=pd.Series(h).rolling(bw).max().values
    box_lo=pd.Series(l).rolling(bw).min().values
    rows=[]
    hold=12 if weekly else 60
    confirm=4 if weekly else 20
    for w in windows:
        P=rolling_prior_min(l,w) if short else rolling_prior_max(h,w)
        start=max(w+25, 80 if not weekly else 30)
        for t0 in range(start, n-hold-1):
            if not weekly and dates[t0]<np.datetime64("2009-01-01"): continue
            if short:
                if not (c[t0]<P[t0] and c[t0-1]>=P[t0-1]): continue
            else:
                if not (c[t0]>P[t0] and c[t0-1]<=P[t0-1]): continue
            vol_base=v[t0-20:t0].mean() if not weekly else v[t0-4:t0].mean()
            tr_base=tr[t0-20:t0].mean() if not weekly else tr[t0-4:t0].mean()
            if vol_base<=0 or tr_base<=0: continue
            # pre-structure features at t0 (60d basis; box over [t0-60,t0) )
            if t0>=bw:
                box60=h[t0-bw:t0].max()/l[t0-bw:t0].min()-1
                ret60_pre=c[t0]/c[t0-bw]-1
            else:
                box60=np.nan; ret60_pre=np.nan
            for t1 in range(t0+1, min(t0+confirm+1, n-hold)):
                E=c[t1]
                if short:
                    if E<=c[t0]: continue
                    width=(P[t0]-E)/E
                else:
                    if E>=c[t0]: continue
                    width=(E-P[t0])/E
                if not (0.02<=width<0.08): continue
                if weekly:
                    vol_r=v[t1]/vol_base; tr_r=tr[t1]/tr_base
                    atr_r=tr[t1]/tr20[t1] if tr20[t1]>0 else np.nan
                else:
                    vol_r=vol3[t1]/vol_base; tr_r=tr5[t1]/tr_base
                    atr_r=tr5[t1]/tr20[t1] if tr20[t1]>0 else np.nan
                r=sim_short(o,h,l,c,t1,E,P[t0],hold) if short else sim_long(o,h,l,c,t1,E,P[t0],hold)
                mfe=(E-l[t1+1:t1+21].min())/E if short else (h[t1+1:t1+21].max()/E-1 if not weekly else h[t1+1:t1+5].max()/E-1)
                rows.append(dict(sym=sym,win=w,t0=t0,t1=t1,date=pd.Timestamp(dates[t1]),
                    width=width,vol3=vol_r,tr5_pre=tr_r,atr5_20=atr_r,
                    box60=box60,ret60_pre=ret60_pre,nlim20=nlim20[t0],
                    dist_ma60=(E/ma60[t1]-1) if ma60[t1]>0 else np.nan,
                    mfe20=mfe,r_trail=r))
    return rows

def to_weekly(df):
    d=df.set_index("date").resample("W-FRI").agg(
        open=("open","first"),high=("high","max"),low=("low","min"),
        close=("close","last"),volume=("volume","sum")).dropna().reset_index()
    return d[d.volume>0].reset_index(drop=True)

def main():
    files=sorted(glob.glob(os.path.join(DATA,"*.pkl")))
    files=[f for f in files if not os.path.basename(f).startswith("_")]
    all_rows, wk_rows, sh_rows=[],[],[]
    for fi,path in enumerate(files):
        df=load_stock(path)
        if df is None: continue
        sym=os.path.basename(path)[:-4]
        all_rows+=scan(df,sym)
        sh_rows+=scan(df,sym,windows=(60,),short=True)
        wk=to_weekly(df)
        if len(wk)>=60:
            wk_rows+=scan(wk,sym,windows=(12,),weekly=True)
        if fi%1000==0: print(fi,len(all_rows),len(sh_rows),len(wk_rows),flush=True)
    for name,rows in [("expand_pool.csv",all_rows),("expand_short.csv",sh_rows),("expand_weekly.csv",wk_rows)]:
        d=pd.DataFrame(rows); d.to_csv(os.path.join(BASE,name),index=False)
        print(name,len(d),flush=True)

if __name__=="__main__":
    main()
