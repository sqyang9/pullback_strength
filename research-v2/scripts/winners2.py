#!/usr/bin/env python3
"""Launch-point features + coverage over whole wave. Own code."""
import os
import numpy as np, pandas as pd
from replicate import load_stock, BASE, DATA

def features(df, i):
    c,h,l,v = df.close.values, df.high.values, df.low.values, df.volume.values
    prev_c=np.roll(c,1); prev_c[0]=c[0]
    tr=np.maximum(h-l,np.maximum(np.abs(h-prev_c),np.abs(l-prev_c)))/prev_c
    rets=np.zeros(len(c)); rets[1:]=c[1:]/c[:-1]-1
    ma20=c[i-19:i+1].mean(); ma60=c[i-59:i+1].mean(); prior60max=h[i-60:i].max()
    return dict(ret60_pre=c[i]/c[i-60]-1,ret20_pre=c[i]/c[i-20]-1,ret10_pre=c[i]/c[i-10]-1,
        box60=h[i-60:i].max()/l[i-60:i].min()-1,dist_ma20=c[i]/ma20-1,dist_ma60=c[i]/ma60-1,
        ma20_slope=ma20/c[i-39:i-19].mean()-1,vol_ratio5=v[i-4:i+1].mean()/v[i-24:i-4].mean(),
        vol_ratio1=v[i]/v[i-20:i].mean(),tr_comp=tr[i-4:i+1].mean()/tr[i-24:i-4].mean(),
        atr20=tr[i-19:i+1].mean(),breakout60=int(c[i]>prior60max),
        dist_prior_high=c[i]/prior60max-1,drawdown60=c[i]/h[i-60:i+1].max()-1,
        nlim20=int((rets[i-20:i]>0.095).sum()),amount20=np.median((c*v)[i-19:i+1]),
        pos_in_box=(c[i]-l[i-60:i].min())/(h[i-60:i].max()-l[i-60:i].min()+1e-9))

W=pd.read_csv(os.path.join(BASE,"winners_waves.csv"),parse_dates=["date"])
W=W[W.date.dt.year>=2009].reset_index(drop=True)
strict=pd.read_csv(os.path.join(BASE,"strict_features.csv"),parse_dates=["date"])
plat=strict[strict.struct=="平台型"]
pool=pd.read_csv(os.path.join(BASE,"expand_pool.csv"),parse_dates=["date"])
bal=pool[(pool.win==60)&(pool.box60<=.5)&(pool.ret60_pre<=.3)&(pool.nlim20<2)&
         (pool.width>=.03)&(pool.width<.06)&(pool.vol3<=.95)&(pool.tr5_pre<=.70)&(pool.atr5_20<=.85)]
def by(df): return {s:sorted(g.t1.values) for s,g in df.groupby("sym")}
plat_by,strict_by,bal_by=by(plat),by(strict),by(bal)
def any_in(by_,sym,lo,hi): return any(lo<=t<=hi for t in by_.get(sym,[]))

rows=[]
for sym,g in W.groupby("sym"):
    df=load_stock(os.path.join(DATA,sym+".pkl"))
    if df is None: continue
    c,h=df.close.values,df.high.values; n=len(df)
    for _,r in g.iterrows():
        i=int(r.idx); peak=i+int(r.days_to_peak)
        if peak>=n: peak=n-1
        # launch: first close > prior60max in [i, peak]; else first close>MA60; else trough+10
        launch=None
        for j in range(max(i,60),peak+1):
            if c[j]>h[j-60:j].max(): launch=j; break
        launch_type="break60"
        if launch is None:
            for j in range(max(i,60),peak+1):
                if c[j]>c[j-59:j+1].mean(): launch=j; break
            launch_type="above_ma60" if launch is not None else "none"
        if launch is None: launch=min(i+10,peak)
        f=features(df,launch) if launch>=80 else {}
        rows.append(dict(sym=sym,trough=i,peak=peak,launch=launch,launch_type=launch_type,
            trough_date=r.date,launch_date=df.date.iloc[launch],gain60=r.gain60,
            gain_from_launch=h[launch:peak+1].max()/c[launch]-1 if peak>=launch else np.nan,
            days_trough_to_launch=launch-i,
            sig_platform_wave=any_in(plat_by,sym,i,peak),
            sig_balanced_wave=any_in(bal_by,sym,i,peak),
            sig_strict_wave=any_in(strict_by,sym,i,peak),
            sig_platform_launch=any_in(plat_by,sym,launch-5,launch+25),
            **{("L_"+k):v for k,v in f.items()}))
L=pd.DataFrame(rows)
print(len(L)); print(L.launch_type.value_counts(normalize=True))
print("coverage wave: platform",L.sig_platform_wave.mean(),"balanced",L.sig_balanced_wave.mean(),"strict",L.sig_strict_wave.mean())
print("coverage launch+-: platform",L.sig_platform_launch.mean())
print("days trough->launch median",L.days_trough_to_launch.median(),"gain_from_launch median",L.gain_from_launch.median())
print(L[[c for c in L.columns if c.startswith("L_")]].median().to_string())
L.to_csv(os.path.join(BASE,"winners_launch.csv"),index=False)
# taxonomy at launch
def tax(r):
    if r.sig_platform_wave: return "1平台回踩覆盖(全波段)"
    if r.sig_balanced_wave: return "2均衡档覆盖"
    if r.sig_strict_wave: return "3严格信号覆盖(非平台)"
    if r.launch_type=="break60" and r.gain_from_launch>=0.5: return "4突破60日高直拉(无回踩信号)"
    if r.launch_type=="break60": return "5突破60日高(涨幅多在突破前)"
    if r.launch_type=="above_ma60": return "6站上MA60型(未破60日高)"
    return "7其他/无发射点"
L["tax2"]=L.apply(tax,axis=1)
print(L.tax2.value_counts(normalize=True).to_string())
L.to_csv(os.path.join(BASE,"winners_launch.csv"),index=False)
# era + gain>=100 subset coverage
for name,sub in [(">=100%",L[L.gain60>=1]),("2017+",L[L.trough_date.dt.year>=2017]),("2009-2016",L[L.trough_date.dt.year<=2016])]:
    print(name,len(sub),"plat",sub.sig_platform_wave.mean(),"bal",sub.sig_balanced_wave.mean(),"strict",sub.sig_strict_wave.mean())
