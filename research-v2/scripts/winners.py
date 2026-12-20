#!/usr/bin/env python3
"""Step1: reverse-engineer big-move (>=50% in 60d) initiation features.
Own code, Sina qfq data in data/. No original-repo code."""
import os, glob, json
import numpy as np, pandas as pd
from replicate import load_stock, BASE, DATA

rng = np.random.default_rng(42)

def features(df, i):
    c,h,l,v = df.close.values, df.high.values, df.low.values, df.volume.values
    prev_c = np.roll(c,1); prev_c[0]=c[0]
    tr = np.maximum(h-l, np.maximum(np.abs(h-prev_c), np.abs(l-prev_c)))/prev_c
    rets = np.zeros(len(c)); rets[1:] = c[1:]/c[:-1]-1
    ma20 = c[i-19:i+1].mean(); ma60 = c[i-59:i+1].mean()
    prior60max = h[i-60:i].max()
    return dict(
        ret60_pre=c[i]/c[i-60]-1, ret20_pre=c[i]/c[i-20]-1, ret10_pre=c[i]/c[i-10]-1,
        box60=h[i-60:i].max()/l[i-60:i].min()-1,
        dist_ma20=c[i]/ma20-1, dist_ma60=c[i]/ma60-1,
        ma20_slope=ma20/c[i-39:i-19].mean()-1,
        vol_ratio5=v[i-4:i+1].mean()/v[i-24:i-4].mean(),
        vol_ratio1=v[i]/v[i-20:i].mean(),
        tr_comp=tr[i-4:i+1].mean()/tr[i-24:i-4].mean(),
        atr20=tr[i-19:i+1].mean(),
        breakout60=int(c[i]>prior60max),
        dist_prior_high=c[i]/prior60max-1,
        drawdown60=c[i]/h[i-60:i+1].max()-1,
        nlim20=int((rets[i-20:i]>0.095).sum()),
        amount20=np.median((c*v)[i-19:i+1]),  # qfq price*vol, relative proxy only
        pos_in_box=(c[i]-l[i-60:i].min())/(h[i-60:i].max()-l[i-60:i].min()+1e-9),
    )

files = sorted(glob.glob(os.path.join(DATA,"*.pkl")))
files = [f for f in files if not os.path.basename(f).startswith("_")]
waves, controls = [], []
# platform / balanced signal lookup for coverage classification
strict = pd.read_csv(os.path.join(BASE,"strict_features.csv"), parse_dates=["date"])
plat = strict[strict.struct=="平台型"]
plat_by = {s: sorted(g.t1.values) for s,g in plat.groupby("sym")}
strict_by = {s: sorted(g.t1.values) for s,g in strict.groupby("sym")}
pool = pd.read_csv(os.path.join(BASE,"expand_pool.csv"), parse_dates=["date"])
bal = pool[(pool.win==60)&(pool.box60<=.5)&(pool.ret60_pre<=.3)&(pool.nlim20<2)&
           (pool.width>=.03)&(pool.width<.06)&(pool.vol3<=.95)&(pool.tr5_pre<=.70)&(pool.atr5_20<=.85)]
bal_by = {s: sorted(g.t1.values) for s,g in bal.groupby("sym")}

def has_near(by, sym, i, lo=-5, hi=25):
    arr = by.get(sym, [])
    return any(i+lo <= t <= i+hi for t in arr)

used = 0
for fi, path in enumerate(files):
    df = load_stock(path)
    if df is None: continue
    used += 1
    sym = os.path.basename(path)[:-4]
    c,h,l = df.close.values, df.high.values, df.low.values
    dates = df.date.values
    n = len(df)
    if n < 200: continue
    # future 60d max high (excluding today)
    fwd_max = pd.Series(h).shift(-1).rolling(60).max().shift(-59).values
    # rolling on reversed is easier:
    fwd_max = np.full(n, np.nan)
    # max of h[i+1:i+61] via cumulative trick with pandas reversed
    rev = pd.Series(h[::-1]).rolling(60).max().values[::-1]  # max h[i-59:i+1]
    fwd_max[:-60] = rev[60:]  # max h[i+1:i+61]
    gain = fwd_max/c - 1
    elig = np.where((np.arange(n)>=80)&(np.arange(n)<n-61)&(dates>=np.datetime64("2009-01-01")))[0]
    if len(elig)==0: continue
    # random controls: ~6 per stock
    for i in rng.choice(elig, size=min(6,len(elig)), replace=False):
        r = features(df,int(i)); r.update(sym=sym, idx=int(i), date=pd.Timestamp(dates[i]),
                                         gain60=float(gain[i]), group="random")
        controls.append(r)
    # big waves: gain>=50%, start at local low area: close within 5% of prior 20d min close OR any,
    # greedy by gain desc with >=60d spacing per stock
    cand_idx = elig[gain[elig]>=0.50]
    if len(cand_idx)==0: continue
    order = cand_idx[np.argsort(-gain[cand_idx])]
    chosen = []
    for i in order:
        if any(abs(int(i)-j)<60 for j in chosen): continue
        # refine start: lowest close in [i-10, i+10] that still has gain>=45%
        lo,hi = max(80,int(i)-10), min(n-62,int(i)+10)
        seg = np.arange(lo,hi+1)
        seg = seg[gain[seg]>=0.45]
        if len(seg)==0: continue
        start = int(seg[np.argmin(c[seg])])
        if any(abs(start-j)<60 for j in chosen): continue
        chosen.append(start)
    for i in chosen:
        r = features(df,i)
        peak_rel = int(np.argmax(h[i+1:i+61]))+1
        # initiation type flags (observable-ish path in first 15d, for classification only)
        prior60max = h[i-60:i].max()
        broke = bool((c[i:i+16]>prior60max).any())
        ret15 = c[min(i+15,n-1)]/c[i]-1
        maxdd15 = (l[i+1:i+16].min()/c[i]-1) if i+16<=n else np.nan
        r.update(sym=sym, idx=int(i), date=pd.Timestamp(dates[i]), gain60=float(gain[i]),
                 days_to_peak=peak_rel, group="wave",
                 has_platform=has_near(plat_by,sym,i), has_balanced=has_near(bal_by,sym,i),
                 has_strict=has_near(strict_by,sym,i),
                 broke_prior60_15d=broke, ret15=float(ret15), maxdd15=float(maxdd15))
        waves.append(r)
    if fi%1000==0: print(fi, "waves", len(waves), "controls", len(controls), flush=True)

W = pd.DataFrame(waves); C = pd.DataFrame(controls)
print("stocks", used, "waves", len(W), "controls", len(C))
W.to_csv(os.path.join(BASE,"winners_waves.csv"), index=False)
C.to_csv(os.path.join(BASE,"winners_controls.csv"), index=False)

# platform pool features at t1 (same feature definitions)
prows=[]
cache={}
for _,r in plat.iterrows():
    if r.sym not in cache: cache[r.sym]=load_stock(os.path.join(DATA,r.sym+".pkl"))
    df=cache[r.sym]
    if df is None or int(r.t1)>=len(df): continue
    f=features(df,int(r.t1)); f.update(sym=r.sym, idx=int(r.t1), date=r.date, group="platform")
    prows.append(f)
P=pd.DataFrame(prows); P.to_csv(os.path.join(BASE,"winners_platform.csv"),index=False)
print("platform feats", len(P))

# enrichment stats
FEATS=["ret60_pre","ret20_pre","box60","dist_ma20","dist_ma60","ma20_slope","vol_ratio5",
       "vol_ratio1","tr_comp","atr20","dist_prior_high","drawdown60","nlim20","pos_in_box"]
def auc(a,b):
    a=np.asarray(a,float); b=np.asarray(b,float)
    a=a[~np.isnan(a)]; b=b[~np.isnan(b)]
    # rank-based AUC P(a>b)
    allv=np.concatenate([a,b]); ranks=pd.Series(allv).rank().values
    return (ranks[:len(a)].sum()-len(a)*(len(a)+1)/2)/(len(a)*len(b))
rows=[]
for f in FEATS:
    for name, ref in [("random",C),("platform",P)]:
        rows.append(dict(feat=f, ref=name,
            wave_med=W[f].median(), ref_med=ref[f].median(),
            wave_q25=W[f].quantile(.25), wave_q75=W[f].quantile(.75),
            ref_q25=ref[f].quantile(.25), ref_q75=ref[f].quantile(.75),
            auc=auc(W[f],ref[f])))
    rows.append(dict(feat=f, ref="log_amount" if f=="amount20" else "", wave_med=np.nan, ref_med=np.nan,
                     wave_q25=np.nan,wave_q75=np.nan,ref_q25=np.nan,ref_q75=np.nan,auc=np.nan))
# amount log separately
for name, ref in [("random",C),("platform",P)]:
    rows.append(dict(feat="log_amount20", ref=name, wave_med=np.log10(W.amount20).median(),
        ref_med=np.log10(ref.amount20).median(), wave_q25=np.log10(W.amount20).quantile(.25),
        wave_q75=np.log10(W.amount20).quantile(.75), ref_q25=np.log10(ref.amount20).quantile(.25),
        ref_q75=np.log10(ref.amount20).quantile(.75), auc=auc(np.log10(W.amount20),np.log10(ref.amount20))))
E=pd.DataFrame(rows); E=E[E.ref!=""]
E.to_csv(os.path.join(BASE,"winners_enrichment.csv"),index=False)
print(E.to_string(float_format=lambda x:f"{x:.3f}"))

# binary enrichments
def share(df, cond): return float(cond(df).mean())
bins = {
 "平台结构(box<=35%&ret60<=30%)": lambda d:(d.box60<=.35)&(d.ret60_pre<=.30),
 "加速(ret60>60%|nlim>=2|box>60%)": lambda d:(d.ret60_pre>.60)|(d.nlim20>=2)|(d.box60>.60),
 "距MA60 5-12%": lambda d:(d.dist_ma60>=.05)&(d.dist_ma60<=.12),
 "距MA60<0(均线下)": lambda d:d.dist_ma60<0,
 "距MA60>20%": lambda d:d.dist_ma60>.20,
 "波动压缩tr_comp<=0.8": lambda d:d.tr_comp<=0.8,
 "量比5>=1.5": lambda d:d.vol_ratio5>=1.5,
 "已突破60日高": lambda d:d.breakout60==1,
 "距前高-5%以内": lambda d:d.dist_prior_high>=-0.05,
 "60日回撤<=-20%": lambda d:d.drawdown60<=-0.20,
}
print("\nbinary shares wave/random/platform")
for k,fn in bins.items():
    print(k, f"{share(W,fn):.3f}", f"{share(C,fn):.3f}", f"{share(P,fn):.3f}")

print("\nwave coverage: platform", W.has_platform.mean(), "balanced", W.has_balanced.mean(),
      "strict", W.has_strict.mean(), "broke15", W.broke_prior60_15d.mean())
print("waves by era", W.groupby(W.date.dt.year<=2016).size().to_dict())
print("gain60 quantiles", W.gain60.quantile([.25,.5,.75,.9]).to_dict())
print("days_to_peak median", W.days_to_peak.median())
# mutually exclusive initiation taxonomy
def tax(r):
    if r.has_platform: return "1平台回踩信号覆盖"
    if r.has_balanced: return "2均衡档图形覆盖(非严格平台)"
    if r.broke_prior60_15d and r.ret15>=0.20: return "3暴力突破无回踩"
    if r.broke_prior60_15d: return "4突破前高(其他)"
    if r.dist_ma60<0: return "5均线下反转启动"
    if r.dist_ma60>0.20: return "6趋势中途加速"
    return "7其他"
W["tax"]=W.apply(tax,axis=1)
print(W.tax.value_counts(normalize=True).to_string())
W.to_csv(os.path.join(BASE,"winners_waves.csv"),index=False)
json.dump(dict(n_waves=len(W),n_controls=len(C),n_platform=len(P)),open(os.path.join(BASE,"winners_meta.json"),"w"))
