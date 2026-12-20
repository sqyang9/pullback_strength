#!/usr/bin/env python3
"""Step2: interpretable score + graphic overlay. Logistic regression (own IRLS/gradient),
train <=2016, validate >=2017. Universe: broad graphic pool from expand_pool win=60."""
import os, json
import numpy as np, pandas as pd
from replicate import load_stock, BASE, DATA

rng=np.random.default_rng(20261218)
pool=pd.read_csv(os.path.join(BASE,"expand_pool.csv"),parse_dates=["date"])
# broad pool: breakout+pullback candidates, loose graphic prefilter
broad=pool[(pool.win==60)&(pool.width>=.03)&(pool.width<.06)&(pool.box60<=0.80)&
           (pool.ret60_pre<=0.60)&(pool.tr5_pre<=1.00)&(pool.vol3<=1.50)&(pool.atr5_20<=1.00)&
           (pool.nlim20<4)].copy()
def dedup_df(sub):
    sub=sub.sort_values(["sym","t1"]); keep=[]; last={}
    syms,t0s,t1s=sub.sym.values,sub.t0.values,sub.t1.values
    for i in range(len(sub)):
        if t0s[i]<=last.get(syms[i],-10**9)+20: continue
        keep.append(i); last[syms[i]]=t1s[i]
    return sub.iloc[keep].sort_values("date").drop_duplicates(["sym","t0"]).reset_index(drop=True)
B=dedup_df(broad)
print("broad dedup",len(B), B.date.dt.year.min(), B.date.dt.year.max(), "R", B.r_trail.mean())

# extra features at t1 grouped by sym
extra=[]
for sym,g in B.groupby("sym"):
    df=load_stock(os.path.join(DATA,sym+".pkl"))
    if df is None:
        for idx in g.index: extra.append((idx,)+ (np.nan,)*6)
        continue
    c,h,l,v=df.close.values,df.high.values,df.low.values,df.volume.values
    for idx,r in g.iterrows():
        t0,t1=int(r.t0),int(r.t1)
        if t1>=len(df) or t1<80:
            extra.append((idx,)+(np.nan,)*6); continue
        E=c[t1]; P=E*(1-r.width)
        ma20=c[t1-19:t1+1].mean()
        atr20=np.mean(np.maximum(h-l,np.maximum(np.abs(h-np.roll(c,1)),np.abs(l-np.roll(c,1))))[t1-19:t1+1])/E
        extra.append((idx, E/ma20-1, c[t0]/P-1, t1-t0, 1-E/c[t0],
                      v[t0]/v[t0-20:t0].mean(), np.log10(np.median((c*v)[t1-19:t1+1]))))
E=pd.DataFrame(extra,columns=["idx","dist_ma20","breakout","pull_days","pull_depth","vol_t0","log_amount"]).set_index("idx")
B=B.join(E)
B=B.dropna(subset=["dist_ma20"]).reset_index(drop=True)
print("with extra",len(B))
B.to_csv(os.path.join(BASE,"score_pool.csv"),index=False)

FEATS=["width","vol3","tr5_pre","atr5_20","box60","ret60_pre","nlim20","dist_ma60",
       "dist_ma20","breakout","pull_days","pull_depth","vol_t0","log_amount"]
# winsorize by train quantiles, standardize by train
train=B[B.date.dt.year<=2016].copy(); valid=B[B.date.dt.year>=2017].copy()
print("train",len(train),"valid",len(valid))
lo=train[FEATS].quantile(.01); hi=train[FEATS].quantile(.99)
def prep(d):
    X=d[FEATS].clip(lower=lo,upper=hi,axis=1)
    return X
Xtr_raw=prep(train); mu,sd=Xtr_raw.mean(),Xtr_raw.std().replace(0,1)
def design(d):
    X=(prep(d)-mu)/sd
    return np.column_stack([np.ones(len(d)),X.values])
y=(train.r_trail>0).astype(float).values  # predict win; also try big-win below
X=design(train)
# L2 logistic via gradient descent
def fit_logistic(X,y,lam=1.0,iters=3000,lr=0.1):
    w=np.zeros(X.shape[1])
    for it in range(iters):
        z=X@w; p=1/(1+np.exp(-z))
        grad=X.T@(p-y)/len(y)+lam*np.r_[0,w[1:]]/len(y)
        w-=lr*grad
    return w
w=fit_logistic(X,y,lam=10.0)
coef=dict(zip(["intercept"]+FEATS,w))
print("coef win-model", {k:round(float(v),3) for k,v in coef.items()})
B["score"]=1/(1+np.exp(-(design(B)@w)))
# second model: P(R>=2)
y2=(train.r_trail>=2).astype(float).values
w2=fit_logistic(X,y2,lam=10.0)
print("coef bigwin-model", {k:round(float(v),3) for k,v in zip(["intercept"]+FEATS,w2)})
B["score_big"]=1/(1+np.exp(-(design(B)@w2)))
train=B[B.date.dt.year<=2016]; valid=B[B.date.dt.year>=2017]
B.to_csv(os.path.join(BASE,"score_pool_scored.csv"),index=False)

def mcl(x):
    m=cur=0
    for v in x:
        cur=cur+1 if v<=0 else 0; m=max(m,cur)
    return m
def boot_ci(d,col="r_trail",Bm=1000):
    if len(d)<10: return (np.nan,np.nan)
    g=d.assign(ym=d.date.dt.to_period("M").astype(str)).groupby("ym")[col].agg(["sum","count"])
    if len(g)<5: return (np.nan,np.nan)
    s,c=g["sum"].values,g["count"].values
    pick=rng.integers(0,len(g),(Bm,len(g)))
    means=s[pick].sum(1)/c[pick].sum(1)
    return tuple(np.percentile(means,[2.5,97.5]))
def stats(d,label,years):
    d=d.sort_values("date")
    if len(d)==0: return dict(label=label,n=0)
    lo_,hi_=boot_ci(d)
    return dict(label=label,n=len(d),per_year=len(d)/years,r_mean=float(d.r_trail.mean()),
                ci_lo=float(lo_),ci_hi=float(hi_),win=float((d.r_trail>0).mean()),
                mcl=int(mcl(d.r_trail.values)),total_r=float(d.r_trail.sum()),
                hit10=float((d.mfe20>=.10).mean()))
YEARS_TR=8.0; YEARS_VA=10.0  # 2009-2016 / 2017-2026 approx
rows=[]
# score deciles in validation (decile edges from train)
for sc in ["score","score_big"]:
    edges=np.quantile(train[sc],np.linspace(0,1,11)); edges[0]-=1e-9; edges[-1]+=1e-9
    valid=valid.assign(_d=pd.cut(valid[sc],edges,labels=False))
    for d_ in range(10):
        rows.append({**stats(valid[valid._d==d_],f"{sc} decile{d_+1} (valid)",YEARS_VA),"group":"decile"})
    # top quantiles
    for q in [0.5,0.7,0.8,0.9,0.95]:
        thr=np.quantile(train[sc],q)
        rows.append({**stats(valid[valid[sc]>=thr],f"{sc} top{100-int(q*100)}% (valid)",YEARS_VA),"group":"topq"})
        rows.append({**stats(train[train[sc]>=thr],f"{sc} top{100-int(q*100)}% (train)",YEARS_TR),"group":"topq_train"})

# graphic balanced subset within broad pool (note: dedup within broad, counts may differ from expand_report)
def balanced(d):
    return d[(d.box60<=.5)&(d.ret60_pre<=.3)&(d.nlim20<2)&(d.vol3<=.95)&(d.tr5_pre<=.70)&(d.atr5_20<=.85)]
for name,d,yrs in [("train",train,YEARS_TR),("valid",valid,YEARS_VA)]:
    bal=balanced(d)
    rows.append({**stats(bal,f"pure graphic balanced ({name})",yrs),"group":"compare"})
    rows.append({**stats(d,f"broad pool all ({name})",yrs),"group":"compare"})
    # score overlay on graphic: top half / top tercile by score within balanced (thr from train balanced)
    bal_tr=balanced(train)
    for q in [0.5,0.67]:
        thr=np.quantile(bal_tr.score,q)
        rows.append({**stats(bal[bal.score>=thr],f"graphic+score top{100-int(q*100)}% ({name})",yrs),"group":"compare"})
    # pure score matched count to balanced valid count: threshold from train score quantile matching bal share
    share=len(bal_tr)/len(train)
    thr=np.quantile(train.score,1-share)
    rows.append({**stats(d[d.score>=thr],f"pure score matched-n ({name})",yrs),"group":"compare"})
    # score top decile intersect loose graphic (box<=.5 ret<=.3)
    thr90=np.quantile(train.score,0.9)
    rows.append({**stats(d[(d.score>=thr90)&(d.box60<=.5)&(d.ret60_pre<=.3)],
                          f"score top10% + loose platform ({name})",yrs),"group":"compare"})

R=pd.DataFrame(rows)
R.to_csv(os.path.join(BASE,"score_results.csv"),index=False)
pd.set_option("display.width",200)
print(R.to_string(float_format=lambda x:f"{x:.3f}"))
json.dump({"coef_win":{k:float(v) for k,v in coef.items()},
           "coef_big":{k:float(v) for k,v in zip(["intercept"]+FEATS,w2)},
           "n_broad":len(B),"n_train":len(train),"n_valid":len(valid)},
          open(os.path.join(BASE,"score_meta.json"),"w"),indent=1)

# --- corrected graphic comparison: dedup WITHIN balanced subset (expand_report caliber) ---
bal_all = pool[(pool.win==60)&(pool.box60<=.5)&(pool.ret60_pre<=.3)&(pool.nlim20<2)&
               (pool.width>=.03)&(pool.width<.06)&(pool.vol3<=.95)&(pool.tr5_pre<=.70)&(pool.atr5_20<=.85)].copy()
bal_d = dedup_df(bal_all)
# extra features for bal_d
extra=[]
for sym,g in bal_d.groupby("sym"):
    df=load_stock(os.path.join(DATA,sym+".pkl"))
    c,h,l,v=df.close.values,df.high.values,df.low.values,df.volume.values
    for idx,r in g.iterrows():
        t0,t1=int(r.t0),int(r.t1); E=c[t1]; P=E*(1-r.width)
        extra.append((idx,E/c[t1-19:t1+1].mean()-1,c[t0]/P-1,t1-t0,1-E/c[t0],
                      v[t0]/v[t0-20:t0].mean(),np.log10(np.median((c*v)[t1-19:t1+1]))))
E2=pd.DataFrame(extra,columns=["idx","dist_ma20","breakout","pull_days","pull_depth","vol_t0","log_amount"]).set_index("idx")
bal_d=bal_d.join(E2)
bal_d["score"]=1/(1+np.exp(-(design(bal_d)@w)))
bal_d["score_big"]=1/(1+np.exp(-(design(bal_d)@w2)))
bal_d.to_csv(os.path.join(BASE,"score_balanced.csv"),index=False)
rows2=[]
for name,d,yrs in [("train",bal_d[bal_d.date.dt.year<=2016],YEARS_TR),
                   ("valid",bal_d[bal_d.date.dt.year>=2017],YEARS_VA),
                   ("all",bal_d,17.0)]:
    rows2.append({**stats(d,f"graphic balanced dedup-in-subset ({name})",yrs),"group":"compare2"})
    bal_tr=bal_d[bal_d.date.dt.year<=2016]
    for q in [0.5,0.67]:
        thr=np.quantile(bal_tr.score,q)
        rows2.append({**stats(d[d.score>=thr],f"graphic+score top{100-int(q*100)}% dedup ({name})",yrs),"group":"compare2"})
        thrb=np.quantile(bal_tr.score_big,q)
        rows2.append({**stats(d[d.score_big>=thrb],f"graphic+score_big top{100-int(q*100)}% dedup ({name})",yrs),"group":"compare2"})
R2=pd.DataFrame(rows2); R2.to_csv(os.path.join(BASE,"score_results2.csv"),index=False)
print(R2.to_string(float_format=lambda x:f"{x:.3f}"))
