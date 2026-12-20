#!/usr/bin/env python3
"""Expansion frontier evaluation on expand_pool.csv. Own code."""
import os, itertools
import numpy as np, pandas as pd
BASE=os.path.dirname(os.path.abspath(__file__))
rng=np.random.default_rng(20261218)
YEARS=17.0

pool=pd.read_csv(os.path.join(BASE,"expand_pool.csv"),parse_dates=["date"])

def dedup(sub):
    """first confirmation per anchor + same-stock spacing (deep_analysis caliber)"""
    sub=sub.sort_values(["sym","t1"])
    keep=[]; last={}
    syms=sub.sym.values; t0s=sub.t0.values; t1s=sub.t1.values; idx=sub.index.values
    for i in range(len(sub)):
        if t0s[i]<=last.get(syms[i],-10**9)+20: continue
        keep.append(idx[i]); last[syms[i]]=t1s[i]
    s=pool.loc[keep] if sub is not None and len(keep) else sub.iloc[0:0]
    # note: pool global only valid for main pool; caller passes pool subsets
    return s.sort_values("t1").drop_duplicates(["sym","t0"])

def dedup_df(sub):
    sub=sub.sort_values(["sym","t1"])
    keep=[]; last={}
    syms=sub.sym.values; t0s=sub.t0.values; t1s=sub.t1.values; pos=np.arange(len(sub))
    for i in range(len(sub)):
        if t0s[i]<=last.get(syms[i],-10**9)+20: continue
        keep.append(pos[i]); last[syms[i]]=t1s[i]
    s=sub.iloc[keep]
    return s.sort_values("t1").drop_duplicates(["sym","t0"])

def boot_ci(d,B=1000):
    if len(d)<10: return (np.nan,np.nan)
    g=d.assign(ym=d.date.dt.to_period("M").astype(str)).groupby("ym").r_trail.agg(["sum","count"])
    if len(g)<5: return (np.nan,np.nan)
    sums,cnts=g["sum"].values,g["count"].values
    pick=rng.integers(0,len(g),(B,len(g)))
    means=sums[pick].sum(1)/cnts[pick].sum(1)
    return tuple(np.percentile(means,[2.5,97.5]))

def mcl(x):
    m=cur=0
    for v in x:
        cur=cur+1 if v<=0 else 0; m=max(m,cur)
    return m

def stats(d,label,group=""):
    d=d.sort_values("date")
    if len(d)==0: return dict(group=group,label=label,n=0)
    lo,hi=boot_ci(d)
    late=d[d.date.dt.year>=2017]; early=d[d.date.dt.year<=2016]
    return dict(group=group,label=label,n=len(d),per_year=len(d)/YEARS,
        r_mean=d.r_trail.mean(),ci_lo=lo,ci_hi=hi,win=(d.r_trail>0).mean(),
        mcl=mcl(d.r_trail.values),r_late=late.r_trail.mean() if len(late) else np.nan,
        n_late=len(late),r_early=early.r_trail.mean() if len(early) else np.nan,
        total_r=d.r_trail.sum(),hit10=(d.mfe20>=.10).mean())

def cfg(win=60,nlim_max=2,box=.35,ret=.30,vol=.75,tr=.70,atr=.85,wlo=.03,whi=.05,ma60=None,nlim=None):
    m=(pool.win==win)&(pool.box60<=box)&(pool.ret60_pre<=ret)&(pool.width>=wlo)&(pool.width<whi)
    if vol is not None: m&=pool.vol3<=vol
    if tr is not None: m&=pool.tr5_pre<=tr
    if atr is not None: m&=pool.atr5_20<=atr
    if ma60 is not None: m&=pool.dist_ma60<=ma60
    if nlim_max is not None: m&=pool.nlim20<nlim_max
    return dedup_df(pool[m])

results=[]
def add(group,label,**kw):
    d=cfg(**kw); r=stats(d,label,group); r.update({("win_"+k if k=="win" else k):(v if v is not None else np.nan) for k,v in kw.items()})
    results.append(r); print(f"{group:8s} {label:34s} n={r['n']:5d} /yr={r.get('per_year',0):5.1f} R={r.get('r_mean',np.nan):+.3f} CI[{r.get('ci_lo',np.nan):+.2f},{r.get('ci_hi',np.nan):+.2f}] win={r.get('win',np.nan)*100:.0f}% mcl={r.get('mcl','-')} late={r.get('r_late',np.nan):+.3f}({r.get('n_late',0)})",flush=True)
    return d

# baseline
add("基线","平台型基线 box35 ret30")
add("基线","基线+距MA60<=12%",ma60=.12)
# 1 box / ret
for box in [.40,.45,.50,.60,9]: add("箱体",f"box<={box:.0%}" if box<9 else "box不限",box=box)
for ret in [.40,.50,.60,9]: add("涨幅",f"ret60<={ret:.0%}" if ret<9 else "ret不限",ret=ret)
for box,ret in [(.40,.40),(.45,.40),(.45,.50),(.50,.50)]: add("箱体+涨幅",f"box{box:.0%} ret{ret:.0%}",box=box,ret=ret)
# 2 width
for whi in [.06,.07,.08]: add("width",f"width上限{whi:.0%}",whi=whi)
for wlo in [.02,.025]: add("width",f"width下限{wlo:.1%}",wlo=wlo)
# 3 filters
add("三过滤","去vol",vol=None); add("三过滤","去tr",tr=None); add("三过滤","去atr",atr=None)
add("三过滤","三过滤全去",vol=None,tr=None,atr=None)
for v in [.85,.95,1.05]: add("三过滤",f"vol<={v}",vol=v)
for t in [.80,.90,1.0]: add("三过滤",f"tr<={t}",tr=t)
for a in [.95,1.05]: add("三过滤",f"atr<={a}",atr=a)
# 4 window
for w in [40,90,120]: add("突破窗口",f"突破{w}日高",win=w)
# 5 ma60
for m in [.12,.15,.20,None]: add("MA60",f"平台+距MA60<={m}" if m else "平台+MA60不限(=基线)",ma60=m)
for nl in [1,3,None]: add("涨停",f"nlim20<{nl}" if nl else "nlim不限",nlim_max=nl)
# combos grid for frontier
for box,ret,whi,vol,tr,atr,win in itertools.product(
        [.35,.40,.45,.50],[.30,.40,.50],[.05,.06,.07],
        [.75,None],[.70,.85,None],[.85,None],[60,40]):
    add("组合",f"b{box:.0%} r{ret:.0%} w{whi:.0%} vol{vol} tr{tr} atr{atr} win{win}",
        box=box,ret=ret,whi=whi,vol=vol,tr=tr,atr=atr,win=win)

res=pd.DataFrame(results)
res.to_csv(os.path.join(BASE,"expand_scan_results.csv"),index=False)
print("\n=== frontier: per_year>=14 sorted by R ===")
f=res[(res.group=="组合")&(res.per_year>=14)].sort_values("r_mean",ascending=False)
print(f.head(15)[["label","n","per_year","r_mean","ci_lo","ci_hi","win","mcl","r_late","n_late"]].to_string())
print("\n=== per_year>=24 ===")
f=res[(res.group=="组合")&(res.per_year>=24)].sort_values("r_mean",ascending=False)
print(f.head(15)[["label","n","per_year","r_mean","ci_lo","ci_hi","win","mcl","r_late","n_late"]].to_string())
print("\n=== per_year 8-14 ===")
f=res[(res.group=="组合")&(res.per_year>=8)&(res.per_year<14)].sort_values("r_mean",ascending=False)
print(f.head(10)[["label","n","per_year","r_mean","ci_lo","ci_hi","win","mcl","r_late","n_late"]].to_string())
