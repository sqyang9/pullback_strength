#!/usr/bin/env python3
"""Daily platform-forming panel: one row per anchor-day (age 0..19, close>pivot).
Causal features only. Trade outcomes computed later for selected triggers."""
import os, sys, glob
import numpy as np, pandas as pd
from multiprocessing import Pool
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "daily"))
import signals as S
BASE = os.path.dirname(os.path.abspath(__file__))

def work(path):
    sym = os.path.basename(path)[:-4]
    raw, fac = S.load_raw(path)
    if raw is None: return []
    df = S.qfq_df(raw, fac, 200)
    if df is None: return []
    o,h,l,c,v = (df[k].values.astype(float) for k in ["open","high","low","close","volume"])
    dates = df.date.values; n=len(df)
    prev_c=np.roll(c,1); prev_c[0]=c[0]
    tr=np.maximum(h-l,np.maximum(np.abs(h-prev_c),np.abs(l-prev_c)))/prev_c
    rets=np.zeros(n); rets[1:]=c[1:]/c[:-1]-1
    nlim20=pd.Series((rets>0.095).astype(float)).rolling(20).sum().values
    P=pd.Series(h).shift(1).rolling(60).max().values
    ma20=pd.Series(c).rolling(20).mean().values
    ma60=pd.Series(c).rolling(60).mean().values
    vol3=pd.Series(v).rolling(3).mean().values
    tr5=pd.Series(tr).rolling(5).mean().values
    tr20=pd.Series(tr).rolling(20).mean().values
    # confirmation candidate first day per anchor (balanced conditions except dedup)
    conf={}
    for cand in S.platform_candidates(df,sym):
        if (cand['box60']<=.5 and cand['ret60_pre']<=.3 and cand['nlim20']<2
            and .03<=cand['width']<.06 and cand['vol3']<=.95
            and cand['tr5_pre']<=.70 and cand['atr5_20']<=.85):
            t0=cand['t0']
            if t0 not in conf or cand['t1']<conf[t0]: conf[t0]=cand['t1']
    anchor=np.zeros(n,bool)
    anchor[1:]=(c[1:]>P[1:])&(c[:-1]<=P[:-1])
    rows=[]
    for t0 in np.where(anchor)[0]:
        if t0<85 or dates[t0]<np.datetime64("2009-01-01"): continue
        box60=h[t0-60:t0].max()/l[t0-60:t0].min()-1
        ret60=c[t0]/c[t0-60]-1
        if box60>.5 or ret60>.3 or nlim20[t0]>=2: continue
        piv=float(P[t0]); close_t0=float(c[t0])
        width_t0=(close_t0-piv)/close_t0
        zone_nonempty = (piv/0.97 < close_t0)  # [P/.97,P/.94) intersect (-inf,close_t0)
        vol_base=v[t0-20:t0].mean(); tr_base=tr[t0-20:t0].mean()
        if vol_base<=0 or tr_base<=0: continue
        conf_day=conf.get(int(t0), -1)
        min_width_since=1.0; closes_below=0; max_width_since=-1.0
        for d in range(t0, min(t0+20,n)):
            w=(c[d]-piv)/c[d]
            if c[d]<=piv: closes_below+=1
            min_width_since=min(min_width_since,w)
            max_width_since=max(max_width_since,w)
            if c[d]<=piv or w>=0.15: continue
            vol_r=vol3[d]/vol_base; tr_r=tr5[d]/tr_base
            atr_r=tr5[d]/tr20[d] if tr20[d]>0 else np.nan
            miss_width=int(not(.03<=w<.06)); miss_pull=int(c[d]>=close_t0)
            miss_vol=int(vol_r>.95); miss_tr=int(tr_r>.70); miss_atr=int(atr_r>.85)
            rows.append(dict(
                sym=sym,t0=int(t0),d=int(d),age=int(d-t0),
                date=pd.Timestamp(dates[d]),t0_date=pd.Timestamp(dates[t0]),
                pivot=piv,close_t0=close_t0,close=float(c[d]),width=float(w),
                width_t0=float(width_t0),zone_nonempty=bool(zone_nonempty),
                box60=float(box60),ret60=float(ret60),nlim20=float(nlim20[t0]),
                vol_r=float(vol_r),tr_r=float(tr_r),atr_r=float(atr_r),
                n_miss=miss_width+miss_pull+miss_vol+miss_tr+miss_atr,
                miss_width=miss_width,miss_pull=miss_pull,miss_vol=miss_vol,
                miss_tr=miss_tr,miss_atr=miss_atr,
                below_close_t0=bool(c[d]<close_t0),
                closes_below_before=int(closes_below-(1 if c[d]<=piv else 0)),
                min_width_since=float(min_width_since),
                max_width_since=float(max_width_since),
                dist_ma20=float(c[d]/ma20[d]-1) if ma20[d]>0 else np.nan,
                dist_ma60=float(c[d]/ma60[d]-1) if ma60[d]>0 else np.nan,
                ret5=float(c[d]/c[d-5]-1) if d>=5 else np.nan,
                ret20=float(c[d]/c[d-20]-1) if d>=20 else np.nan,
                conf_day=int(conf_day),
                already_conf=bool(conf_day>=0 and d>=conf_day),
                amt20=float(np.mean(c[d-19:d+1]*v[d-19:d+1])) if d>=19 else np.nan,
            ))
    return rows

def main():
    paths=[p for p in sorted(glob.glob(os.path.join(BASE,"data","*.pkl"))) if not p.endswith("_list.pkl")]
    print("stocks",len(paths),flush=True)
    all_rows=[]
    with Pool(4) as pool:
        for i,rows in enumerate(pool.imap_unordered(work,paths,chunksize=20)):
            all_rows+=rows
            if i%1000==0: print(i,len(all_rows),flush=True)
    df=pd.DataFrame(all_rows).sort_values(["date","sym","t0","d"])
    # market state (equal-weight internal index, as existing daily caliber)
    mkt=pd.read_csv(os.path.join(BASE,"daily/2026-12-24/market.csv"),parse_dates=["date"])
    mkt["mkt_state"]=np.where(mkt.dd250<-0.20,"bear_deep",
                       np.where((mkt.idx>mkt.ma60)&(mkt.dd250>-0.10)&(mkt.breadth60>0.5),"strong","range"))
    df=df.merge(mkt[["date","dd250","breadth60","adv","mkt_state"]],on="date",how="left")
    out=os.path.join(BASE,"platform_forming_panel.csv.gz")
    df.to_csv(out,index=False,compression="gzip")
    print(df.shape,df.date.min(),df.date.max())
    print(df.groupby(pd.cut(df.width,[0,.01,.03,.04,.05,.06,.08,.15])).size())
    print("anchors",df.groupby(["sym","t0"]).ngroups)
if __name__=="__main__":
    main()
