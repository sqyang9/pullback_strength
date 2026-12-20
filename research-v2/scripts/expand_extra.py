#!/usr/bin/env python3
import os
import numpy as np, pandas as pd
BASE=os.path.dirname(os.path.abspath(__file__))
rng=np.random.default_rng(7)
pool=pd.read_csv(os.path.join(BASE,"expand_pool.csv"),parse_dates=["date"])

def dedup_df(sub,spacing=20):
    sub=sub.sort_values(["sym","t1"]); keep=[]; last={}
    syms,t0s,t1s=sub.sym.values,sub.t0.values,sub.t1.values
    for i in range(len(sub)):
        if t0s[i]<=last.get(syms[i],-10**9)+spacing: continue
        keep.append(i); last[syms[i]]=t1s[i]
    return sub.iloc[keep].sort_values("t1").drop_duplicates(["sym","t0"])

def boot(d,B=1000):
    if len(d)<10: return (np.nan,np.nan)
    g=d.assign(ym=d.date.dt.to_period("M").astype(str)).groupby("ym").r_trail.agg(["sum","count"])
    if len(g)<5: return (np.nan,np.nan)
    pick=rng.integers(0,len(g),(B,len(g)))
    m=g["sum"].values[pick].sum(1)/g["count"].values[pick].sum(1)
    return tuple(np.percentile(m,[2.5,97.5]))
def mcl(x):
    m=cur=0
    for v in x:
        cur=cur+1 if v<=0 else 0; m=max(m,cur)
    return m
def show(d,label):
    d=d.sort_values("date"); lo,hi=boot(d)
    late=d[d.date.dt.year>=2017]
    eras=[]
    for a,b in [(2009,2016),(2017,2021),(2022,2026)]:
        e=d[(d.date.dt.year>=a)&(d.date.dt.year<=b)]
        eras.append(f"{a}-{b}:{e.r_trail.mean():+.2f}({len(e)})" if len(e) else f"{a}-{b}:-")
    drop5=d.r_trail.sort_values().iloc[:-5].mean() if len(d)>5 else np.nan
    print(f"{label:44s} n={len(d):5d} /yr={len(d)/17:5.1f} R={d.r_trail.mean():+.3f} CI[{lo:+.2f},{hi:+.2f}] "
          f"win={(d.r_trail>0).mean()*100:.0f}% mcl={mcl(d.r_trail.values)} late={late.r_trail.mean():+.3f}({len(late)}) "
          f"dropTop5={drop5:+.3f} totalR={d.r_trail.sum():.0f} | "+" ".join(eras))
    return d

def cfg(df=pool,win=60,box=.35,ret=.30,vol=.75,tr=.70,atr=.85,wlo=.03,whi=.05,ma60=None,nlim=2,spacing=20):
    m=(df.win==win)&(df.box60<=box)&(df.ret60_pre<=ret)&(df.width>=wlo)&(df.width<whi)
    if vol is not None: m&=df.vol3<=vol
    if tr is not None: m&=df.tr5_pre<=tr
    if atr is not None: m&=df.atr5_20<=atr
    if ma60 is not None: m&=df.dist_ma60<=ma60
    if nlim is not None: m&=df.nlim20<nlim
    return dedup_df(df[m],spacing)

base=show(cfg(),"基线 平台型")
# recommended tiers
show(cfg(box=.45,whi=.06),"档1 box45 width<6% (ret30)")
show(cfg(box=.45,ret=.50,whi=.06),"档2 box45 ret50 width<6%")
show(cfg(box=.50,ret=.30,whi=.06,vol=None),"档3 box50 ret30 width<6% 去vol")
show(cfg(box=.45,ret=.50,whi=.06,win=40),"档2变体 win40")
# marginal added samples vs base (by sym+date approx)
def marginal(d,label):
    key=set(zip(base.sym,base.date.astype(str)))
    add=d[[(s,str(dt)) not in key for s,dt in zip(d.sym,d.date)]]
    if len(add): print(f"  边际新增 {label}: n={len(add)} R={add.r_trail.mean():+.3f} late={add[add.date.dt.year>=2017].r_trail.mean():+.3f}")
marginal(cfg(box=.45,whi=.06),"档1")
marginal(cfg(box=.45,ret=.50,whi=.06),"档2")
marginal(cfg(box=.50,ret=.30,whi=.06,vol=None),"档3")
marginal(cfg(vol=None),"去vol")
marginal(cfg(tr=None),"去tr")
marginal(cfg(wlo=.02),"width下限2%")
# unions of windows: merge candidate rows then dedup spacing across windows
for wins in [(40,60),(60,120),(40,60,120)]:
    sub=pool[pool.win.isin(wins)]
    m=(sub.box60<=.35)&(sub.ret60_pre<=.30)&(sub.width>=.03)&(sub.width<.05)&(sub.vol3<=.75)&(sub.tr5_pre<=.70)&(sub.atr5_20<=.85)&(sub.nlim20<2)
    show(dedup_df(sub[m]),f"窗口并集{wins} 平台型")
    m2=(sub.box60<=.45)&(sub.ret60_pre<=.50)&(sub.width>=.03)&(sub.width<.06)&(sub.vol3<=.75)&(sub.tr5_pre<=.70)&(sub.atr5_20<=.85)&(sub.nlim20<2)
    show(dedup_df(sub[m2]),f"窗口并集{wins} 档2参数")
# spacing relaxation
for sp in [10,5,0]:
    show(cfg(spacing=sp),f"基线 同股间隔{sp}日")
# weekly
wk=pd.read_csv(os.path.join(BASE,"expand_weekly.csv"),parse_dates=["date"])
print("weekly pool",len(wk))
# weekly: win12, box/ret on 12wk basis; filters vol/tr/atr as coded; width3-5; spacing 4wk
show(cfg(df=wk,win=12,spacing=4),"周线 平台型(12周突破/箱体)")
show(cfg(df=wk,win=12,box=.45,ret=.50,whi=.06,spacing=4),"周线 档2参数")
show(cfg(df=wk,win=12,vol=None,tr=None,atr=None,spacing=4),"周线 平台型 去三过滤")
# short mirror
sh=pd.read_csv(os.path.join(BASE,"expand_short.csv"),parse_dates=["date"])
print("short pool",len(sh))
# mirror platform: box<=35, ret60>=-30% (not already crashed), nlim irrelevant
m=(sh.win==60)&(sh.box60<=.35)&(sh.ret60_pre>=-.30)&(sh.width>=.03)&(sh.width<.05)&(sh.vol3<=.75)&(sh.tr5_pre<=.70)&(sh.atr5_20<=.85)
show(dedup_df(sh[m]),"做空镜像 平台破位")
m=(sh.win==60)&(sh.box60<=.45)&(sh.ret60_pre>=-.50)&(sh.width>=.03)&(sh.width<.06)&(sh.vol3<=.75)&(sh.tr5_pre<=.70)&(sh.atr5_20<=.85)
show(dedup_df(sh[m]),"做空镜像 档2参数")
m=(sh.win==60)&(sh.width>=.03)&(sh.width<.05)&(sh.vol3<=.75)&(sh.tr5_pre<=.70)&(sh.atr5_20<=.85)
show(dedup_df(sh[m]),"做空镜像 全池严格")
