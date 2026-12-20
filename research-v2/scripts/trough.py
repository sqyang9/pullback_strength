#!/usr/bin/env python3
"""Ex-ante trough (deep-drawdown reversal) test. No lookahead:
signal judged at close T using data <=T, buy at T+1 open."""
import os, pickle, glob, json
import numpy as np, pandas as pd
from multiprocessing import Pool

BASE=os.path.dirname(os.path.abspath(__file__)); DATA=os.path.join(BASE,"data")

def load_stock(path):
    try: d=pickle.load(open(path,"rb"))
    except Exception: return None
    kl=d["kline"]
    if not kl or len(kl)<200: return None
    df=pd.DataFrame(kl); df["date"]=pd.to_datetime(df["day"])
    for c in ["open","high","low","close","volume"]: df[c]=df[c].astype(float)
    df=df.sort_values("date").drop_duplicates("date").reset_index(drop=True)
    fac=sorted([(pd.Timestamp(x["d"]),float(x["f"])) for x in d["factor"]])
    if fac:
        fd=np.array([x[0].value for x in fac]); fv=np.array([x[1] for x in fac])
        idx=np.searchsorted(fd,df["date"].values.astype("datetime64[ns]").astype(np.int64),side="right")-1
        f=np.where(idx>=0,fv[np.maximum(idx,0)],fv[0])
        for c in ["open","high","low","close"]: df[c]=df[c].values/f
    df=df[(df["close"]>0)&(df["volume"]>0)].reset_index(drop=True)
    return df

def sim_exit(o,h,l,c,buy_i,E,stop):
    """60 trading days incl buy day; trailing protect=max(stop,.85*max close so far)."""
    maxc=E
    for i in range(buy_i,buy_i+60):
        protect=max(stop,0.85*maxc)
        if l[i]<=protect:
            xp=o[i] if o[i]<protect else protect
            return (xp-E)/(E-stop), i, xp
        maxc=max(maxc,c[i])
    i=buy_i+59
    return (c[i]-E)/(E-stop), i, c[i]

def process(path):
    df=load_stock(path)
    if df is None: return [],[],[]
    sym=os.path.basename(path)[:-4]
    o,h,l,c,v=(df[k].values for k in ["open","high","low","close","volume"])
    dates=df["date"].values; n=len(df)
    ma20=pd.Series(c).rolling(20).mean().values
    ma60=pd.Series(c).rolling(60).mean().values
    hi60=pd.Series(h).shift(1).rolling(60).max().values  # prior 60 highs, excl T
    vol20=pd.Series(v).shift(1).rolling(20).mean().values
    below=(c<ma20).astype(float)
    below15=pd.Series(below).shift(1).rolling(15).sum().values
    rets=np.full(n,np.nan); rets[1:]=c[1:]/c[:-1]-1
    mkt=[(str(pd.Timestamp(dates[i]).date()),float(rets[i])) for i in range(1,n)
         if dates[i]>=np.datetime64("2008-01-01") and abs(rets[i])<0.21]
    sigs=[]; last=-10**9
    for T in range(80,n-61):
        if dates[T]<np.datetime64("2009-01-01"): continue
        if not np.isfinite(ma60[T]) or not np.isfinite(hi60[T]): continue
        dd=c[T]/hi60[T]-1
        if dd>-0.25: continue
        if c[T]>ma60[T]*1.03: continue
        if not (c[T]>ma20[T] and c[T-1]<=ma20[T-1]): continue
        if below15[T]<10: continue
        volr=v[T]/vol20[T]; volr3=v[T-2:T+1].mean()/vol20[T]
        main=volr>=1.2; variant=volr3>=1.1
        if not (main or variant): continue
        if T-last<20: continue
        E=o[T+1]; stop=l[T-19:T+1].min()
        if E<=stop: continue
        last=T
        r,xi,xp=sim_exit(o,h,l,c,T+1,E,stop)
        stop8=E*0.92
        r8,_,_=sim_exit(o,h,l,c,T+1,E,stop8)
        # double bottom: two segment lows in prior 40d within 3%
        lo1=l[T-39:T-14].min(); lo2=l[T-14:T+1].min()
        dbl=bool(0.97<=lo2/lo1<=1.03)
        sigs.append(dict(sym=sym,date=pd.Timestamp(dates[T]),buy_date=pd.Timestamp(dates[T+1]),
            dd=dd,volr=volr,volr3=volr3,main=main,variant=variant,
            dist_ma60=c[T]/ma60[T]-1,dbl=dbl,E=E,stop=stop,width=(E-stop)/E,
            mfe20=h[T+1:T+21].max()/E-1,mfe60=h[T+1:T+61].max()/E-1,
            ret60=c[T+60]/E-1,r_trail=r,r_fixed8=r8,
            exit_date=pd.Timestamp(dates[xi]),exit_p=xp))
    # random pool candidates: (sym,T) handled in second pass via stored arrays? return index info
    cand=[]
    rng=np.random.default_rng(abs(hash(sym))%2**32)
    idx=np.where((dates>=np.datetime64("2009-01-01"))&(np.arange(n)>=80)&(np.arange(n)<n-61))[0]
    if len(idx):
        for T in rng.choice(idx,size=min(12,len(idx)),replace=False):
            E=o[T+1]; stop=l[T-19:T+1].min()
            if E<=stop: continue
            r,_,_=sim_exit(o,h,l,c,T+1,E,stop)
            cand.append(dict(sym=sym,date=pd.Timestamp(dates[T]),dd=c[T]/hi60[T]-1 if np.isfinite(hi60[T]) else np.nan,
                below_ma60=bool(c[T]<ma60[T]) if np.isfinite(ma60[T]) else False,
                mfe60=h[T+1:T+61].max()/E-1,r_trail=r,width=(E-stop)/E))
    return sigs,cand,mkt

def boot_ci(x,months,B=2000,seed=42):
    x=np.asarray(x,float); months=np.asarray(months)
    uniq=np.unique(months); groups={m:x[months==m] for m in uniq}
    rng=np.random.default_rng(seed); means=[]
    for _ in range(B):
        pick=rng.choice(uniq,size=len(uniq),replace=True)
        vals=np.concatenate([groups[m] for m in pick]); means.append(vals.mean())
    return float(np.percentile(means,2.5)),float(np.percentile(means,97.5))

def stats(df,label):
    if len(df)==0: return dict(label=label,n=0)
    d=df.sort_values("date"); r=d.r_trail.values
    streak=mx=0
    for x in r:
        streak=streak+1 if x<=0 else 0; mx=max(mx,streak)
    yrs=(d.date.max()-d.date.min()).days/365.25
    lo,hi=boot_ci(r,d.date.dt.strftime("%Y-%m").values) if len(d)>=30 else (np.nan,np.nan)
    return dict(label=label,n=len(d),per_year=len(d)/max(yrs,1),r_mean=r.mean(),r_med=np.median(r),
        ci_lo=lo,ci_hi=hi,win=(r>0).mean(),max_streak=mx,
        mfe20_10=(d.mfe20>=0.10).mean() if "mfe20" in d else np.nan,
        mfe60_20=(d.mfe60>=0.20).mean(),mfe60_50=(d.mfe60>=0.50).mean(),
        width_med=d.width.median())

if __name__=="__main__":
    files=[f for f in sorted(glob.glob(os.path.join(DATA,"*.pkl"))) if not os.path.basename(f).startswith("_")]
    print("files",len(files),flush=True)
    with Pool(4) as p: res=p.map(process,files,chunksize=20)
    sigs=[s for a,_,_ in res for s in a]; cand=[s for _,b,_ in res for s in b]
    # market equal-weight index
    mrows={}
    for _,_,m in res:
        for dt,r in m:
            s,cnt=mrows.get(dt,(0.0,0)); mrows[dt]=(s+r,cnt+1)
    mdates=sorted(mrows); mret=np.array([mrows[d][0]/mrows[d][1] for d in mdates])
    midx=np.cumprod(1+mret); mma60=pd.Series(midx).rolling(60).mean().values
    mkt_above={d:bool(midx[i]>mma60[i]) if np.isfinite(mma60[i]) else None for i,d in enumerate(mdates)}
    sig=pd.DataFrame(sigs); sig["mkt_above"]=sig.date.dt.strftime("%Y-%m-%d").map(mkt_above)
    sig.to_csv(os.path.join(BASE,"trough_signals.csv"),index=False)
    rnd=pd.DataFrame(cand); rnd.to_csv(os.path.join(BASE,"trough_random.csv"),index=False)
    print("signals(all vol variants)",len(sig),"random",len(rnd),flush=True)
    main=sig[sig.main].copy()
    out=[]
    out.append(stats(main,"主定义 dd>=25% vol>=1.2"))
    out.append(stats(sig[sig.variant],"变体 3日量比>=1.1"))
    out.append(stats(main[main.dd<=-0.35],"主定义 dd>=35%"))
    out.append(stats(main[(main.dd>-0.35)],"主定义 dd 25-35%"))
    out.append(stats(main[main.date<"2017-01-01"],"主定义 2009-2016"))
    out.append(stats(main[main.date>="2017-01-01"],"主定义 2017-2026"))
    for lab,sub in [("量比1.2-1.5",main[(main.volr>=1.2)&(main.volr<1.5)]),
                    ("量比1.5-2",main[(main.volr>=1.5)&(main.volr<2)]),
                    ("量比>=2",main[main.volr>=2]),
                    ("距MA60 <-10%",main[main.dist_ma60<-0.10]),
                    ("距MA60 -10~-3%",main[(main.dist_ma60>=-0.10)&(main.dist_ma60<-0.03)]),
                    ("距MA60 -3~+3%",main[main.dist_ma60>=-0.03]),
                    ("双底",main[main.dbl]),("非双底",main[~main.dbl]),
                    ("大盘MA60上",main[main.mkt_above==True]),
                    ("大盘MA60下",main[main.mkt_above==False]),
                    ("止损宽<8%",main[main.width<0.08]),
                    ("止损宽8-15%",main[(main.width>=0.08)&(main.width<0.15)]),
                    ("止损宽>=15%",main[main.width>=0.15])]:
        out.append(stats(sub,lab))
    # fixed 8% stop variant on main
    m2=main.copy(); m2["r_trail"]=m2["r_fixed8"]; out.append(stats(m2,"主定义 固定8%止损"))
    # random baselines
    rnd2=rnd.copy(); rnd2["mfe20"]=np.nan
    out.append(stats(rnd2,"随机时点(全市场)"))
    deep=rnd2[(rnd2.dd<=-0.25)&(rnd2.below_ma60)]
    out.append(stats(deep,"随机时点(深跌背景内)"))
    res_df=pd.DataFrame(out); res_df.to_csv(os.path.join(BASE,"trough_stats.csv"),index=False)
    pd.set_option("display.width",250)
    print(res_df.round(3).to_string())
    print("main years span",main.date.min(),main.date.max())
    print("main by year:\n",main.groupby(main.date.dt.year).agg(n=("r_trail","size"),r=("r_trail","mean")).round(2).to_string())
