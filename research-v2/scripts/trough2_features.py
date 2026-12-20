#!/usr/bin/env python3
"""Trough iteration v2: build market index/breadth + per-signal ex-ante features.
All features use data <= confirmation day T. Buy T+1 open (from trough_signals.csv)."""
import os, pickle, glob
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

def mkt_rows(path):
    df=load_stock(path)
    if df is None: return []
    c=df.close.values; dates=df.date.values; n=len(df)
    ma60=pd.Series(c).rolling(60).mean().values
    ret=np.full(n,np.nan); ret[1:]=c[1:]/c[:-1]-1
    out=[]
    for i in range(1,n):
        if dates[i]<np.datetime64("2008-06-01"): continue
        if not np.isfinite(ret[i]) or abs(ret[i])>=0.21: continue
        out.append((str(pd.Timestamp(dates[i]).date()),ret[i],
                    1.0 if ret[i]>0 else (0.0 if ret[i]<0 else np.nan),
                    1.0 if (np.isfinite(ma60[i]) and c[i]>ma60[i]) else (0.0 if np.isfinite(ma60[i]) else np.nan)))
    return out

def build_market(files):
    with Pool(8) as p: parts=p.map(mkt_rows,files,chunksize=64)
    rows=[r for part in parts for r in part]
    m=pd.DataFrame(rows,columns=["date","ret","adv","above60"])
    g=m.groupby("date").agg(ret=("ret","mean"),adv=("adv","mean"),breadth60=("above60","mean"),cnt=("ret","size")).reset_index()
    g["date"]=pd.to_datetime(g.date); g=g.sort_values("date").reset_index(drop=True)
    g["idx"]=(1+g.ret).cumprod()*1000
    g["ma20"]=g.idx.rolling(20).mean(); g["ma60"]=g.idx.rolling(60).mean()
    g["hi60"]=g.idx.shift(1).rolling(60).max(); g["hi250"]=g.idx.shift(1).rolling(250).max()
    g["mkt_dd60"]=g.idx/g.hi60-1; g["mkt_dd250"]=g.idx/g.hi250-1
    g["mkt_above20"]=g.idx>g.ma20; g["mkt_above60"]=g.idx>g.ma60
    g["zbt"]=g.adv.ewm(alpha=2/11,adjust=False).mean()
    # Zweig thrust event: zbt from <0.40 to >0.615 within 10 trading days
    z=g.zbt.values; thrust=np.zeros(len(g),bool); last_low=-999
    for i in range(len(g)):
        if z[i]<0.40: last_low=i
        if z[i]>0.615 and i-last_low<=10 and (i==0 or z[i-1]<=0.615): thrust[i]=True
    g["zbt_event"]=thrust
    # days since last thrust (for window filter)
    since=np.full(len(g),9999); last=-9999
    for i in range(len(g)):
        if thrust[i]: last=i
        since[i]=i-last
    g["days_since_zbt"]=since
    # breadth thrust loose: breadth60 crosses up through 0.5 after being <0.3 within 20d
    b=g.breadth60.values; bt=np.zeros(len(g),bool); last_low=-999
    for i in range(len(g)):
        if np.isfinite(b[i]) and b[i]<0.30: last_low=i
        if np.isfinite(b[i]) and b[i]>0.50 and i-last_low<=20 and b[i-1]<=0.50: bt[i]=True
    g["breadth_thrust"]=bt
    since=np.full(len(g),9999); last=-9999
    for i in range(len(g)):
        if bt[i]: last=i
        since[i]=i-last
    g["days_since_bt"]=since
    return g

SIG=None; MKT=None
def init(sig,mkt):
    global SIG,MKT; SIG=sig; MKT=mkt

def feat_rows(path):
    sym=os.path.basename(path)[:-4]
    sub=SIG[SIG.sym==sym]
    if len(sub)==0: return []
    df=load_stock(path)
    if df is None: return []
    o,h,l,c,v=(df[k].values for k in ["open","high","low","close","volume"])
    dates=df.date.values; n=len(df)
    date_to_i={pd.Timestamp(d):i for i,d in enumerate(dates)}
    ma20=pd.Series(c).rolling(20).mean().values
    ma60=pd.Series(c).rolling(60).mean().values
    vol50=pd.Series(v).shift(1).rolling(50).mean().values
    # market index aligned by date
    mkt_idx=MKT.set_index("date").idx
    midx=np.array([mkt_idx.get(pd.Timestamp(d),np.nan) for d in dates])
    rs=c/midx
    rs_hi60=pd.Series(rs).shift(1).rolling(60).max().values
    rs_hi120=pd.Series(rs).shift(1).rolling(120).max().values
    out=[]
    for _,s in sub.iterrows():
        T=date_to_i.get(pd.Timestamp(s.date))
        if T is None or T<130: continue
        f=dict(sym=sym,date=s.date)
        # --- relative strength ---
        f["rs_dd60"]=rs[T]/rs_hi60[T]-1 if np.isfinite(rs_hi60[T]) else np.nan
        f["rs_dd120"]=rs[T]/rs_hi120[T]-1 if np.isfinite(rs_hi120[T]) else np.nan
        f["rs_slope20"]=rs[T]/rs[T-20]-1
        f["rs_slope60"]=rs[T]/rs[T-60]-1
        f["ret20"]=c[T]/c[T-20]-1; f["ret60"]=c[T]/c[T-60]-1
        # RS made new 60d high within last 10d (before/without price)
        f["rs_newhi10"]=bool(np.nanmax(rs[T-9:T+1])>=0.999*np.nanmax(rs[T-69:T+1]))
        # --- higher low / secondary test ---
        lo_early=l[T-59:T-29].min(); lo_late=l[T-29:T+1].min()
        i_early=T-59+int(np.argmin(l[T-59:T-29])); i_late=T-29+int(np.argmin(l[T-29:T+1]))
        rebound=h[i_early:i_late+1].max()/lo_early-1 if i_late>i_early else 0
        f["hl_ratio"]=lo_late/lo_early-1; f["hl_rebound"]=rebound
        f["higher_low"]=bool(lo_late>lo_early*1.02 and rebound>=0.08)
        f["higher_low_strict"]=bool(lo_late>lo_early*1.05 and rebound>=0.10)
        # Wyckoff spring: in last 10d low undercut prior 40d low, close recovered above it
        prior_lo=l[T-49:T-9].min(); recent_lo=l[T-9:T+1].min()
        f["spring"]=bool(recent_lo<prior_lo*0.995 and c[T]>prior_lo*1.02)
        # secondary test on lighter volume: late low near early low, vol lower
        vol_early=v[max(0,i_early-2):i_early+3].mean(); vol_late=v[max(0,i_late-2):i_late+3].mean()
        f["st_vol_ratio"]=vol_late/vol_early if vol_early>0 else np.nan
        f["sec_test"]=bool(abs(lo_late/lo_early-1)<=0.03 and rebound>=0.08 and f["st_vol_ratio"]<0.7)
        # --- volume sequence: panic -> dry-up -> moderate confirm ---
        panic_vol=np.nanmax(v[T-40:T-9]/vol50[T-40:T-9]) if T>=90 else np.nan
        f["panic_volr"]=panic_vol
        dry=v[T-9:T-2].mean()/v[T-40:T-9].mean() if v[T-40:T-9].mean()>0 else np.nan
        f["dryup"]=dry
        f["vol_seq"]=bool(panic_vol>=2.0 and dry<0.7)
        f["vol_seq_loose"]=bool(panic_vol>=1.8 and dry<0.85)
        # --- speed of decline: sharp V vs slow grind ---
        hi60=h[T-60:T].max(); i_hi=T-60+int(np.argmax(h[T-60:T]))
        f["days_from_hi"]=T-i_hi
        f["dd_speed"]=s.dd/max(T-i_hi,1)  # per day, negative
        f["sharp"]=bool(T-i_hi<=25)
        f["grind"]=bool(T-i_hi>=45)
        # base duration: days since first close below MA60 in current episode
        below=np.where(c[:T+1]>=ma60[:T+1])[0]
        f["days_below_ma60"]=T-below[-1] if len(below) else T
        # distance from 20d low at confirm (already bounced how much)
        f["bounce_from_lo20"]=c[T]/l[T-19:T+1].min()-1
        f["dist_ma20"]=c[T]/ma20[T]-1
        out.append(f)
    return out

if __name__=="__main__":
    files=[f for f in sorted(glob.glob(os.path.join(DATA,"*.pkl"))) if not os.path.basename(f).startswith("_")]
    print("files",len(files),flush=True)
    mkt=build_market(files)
    mkt.to_csv(os.path.join(BASE,"trough2_market.csv"),index=False)
    print("market rows",len(mkt),"zbt events",int(mkt.zbt_event.sum()),"breadth thrusts",int(mkt.breadth_thrust.sum()),flush=True)
    print(mkt[mkt.zbt_event][["date","idx","zbt","breadth60"]].to_string(),flush=True)
    sig=pd.read_csv(os.path.join(BASE,"trough_signals.csv"),parse_dates=["date","buy_date"])
    sig=sig[sig.main==True].reset_index(drop=True)
    print("main signals",len(sig),flush=True)
    with Pool(8,initializer=init,initargs=(sig,mkt)) as p:
        parts=p.map(feat_rows,files,chunksize=32)
    feats=pd.DataFrame([r for part in parts for r in part])
    print("feats",len(feats),flush=True)
    df=sig.merge(feats,on=["sym","date"],how="inner")
    mcols=["date","mkt_dd60","mkt_dd250","mkt_above20","mkt_above60","breadth60","zbt","days_since_zbt","days_since_bt","adv"]
    df=df.merge(mkt[mcols],on="date",how="left")
    df["dd_vs_mkt"]=df.dd-df.mkt_dd60
    df["stock_leads"]=df.mkt_above20==False  # stock confirmed above MA20 while mkt below its MA20
    df.to_csv(os.path.join(BASE,"trough2_signals.csv"),index=False)
    print("merged",len(df),flush=True)
    print(df[["rs_dd60","higher_low","spring","vol_seq","sharp","grind","breadth60","days_since_zbt"]].describe(include="all").to_string())
