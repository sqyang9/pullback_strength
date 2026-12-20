#!/usr/bin/env python3
"""Deep dive: where does the money actually come from in the strict signal pool?
Own code, Sina data in data/. No original-repo code used."""
import os, json
import numpy as np, pandas as pd
from replicate import load_stock, BASE, DATA

rng = np.random.default_rng(20261218)
cand = pd.read_csv(os.path.join(BASE, "candidates.csv"), parse_dates=["date"])
strict_raw = cand[(cand.vol3<=.75)&(cand.tr5_pre<=.70)&(cand.atr5_20<=.85)].copy()
print("strict raw rows", len(strict_raw))

# dedup: first confirmation per anchor + same-stock 20d spacing (report.md 916 caliber)
sub = strict_raw.sort_values(["sym","t1"])
keep, last = [], {}
for idx, r in sub.iterrows():
    if r.t0 <= last.get(r.sym, -10**9) + 20:
        continue
    keep.append(idx); last[r.sym] = r.t1
s = cand.loc[keep].sort_values("t1").drop_duplicates(["sym","t0"]).copy()
print("strict deduped", len(s))

# ---- add pre-structure features from price data (qfq) ----
cache = {}
def get(sym):
    if sym not in cache:
        cache[sym] = load_stock(os.path.join(DATA, sym + ".pkl"))
    return cache[sym]

feats = []
for _, r in s.iterrows():
    df = get(r.sym)
    c, h, l, v = df.close.values, df.high.values, df.low.values, df.volume.values
    t0, t1 = int(r.t0), int(r.t1)
    E, P = c[t1], c[t1]*(1-r.width)
    ret60_pre = c[t0]/c[t0-60]-1
    box60 = h[t0-60:t0].max()/l[t0-60:t0].min()-1
    rets = c[1:]/c[:-1]-1
    nlim20 = int((rets[t0-20:t0] > 0.095).sum())
    ma20 = c[t1-19:t1+1].mean(); ma60 = c[t1-59:t1+1].mean()
    ma20_slope = c[t1-19:t1+1].mean()/c[t1-39:t1-19].mean()-1
    atr20 = np.mean(np.maximum(h-l, np.maximum(np.abs(h-np.roll(c,1)), np.abs(l-np.roll(c,1))))[t1-19:t1+1])/c[t1]
    feats.append(dict(
        ret60_pre=ret60_pre, box60=box60, nlim20=nlim20,
        dist_ma20=E/ma20-1, dist_ma60=E/ma60-1, ma20_slope=ma20_slope,
        breakout=c[t0]/P-1, pull_days=t1-t0,
        pull_depth=1-E/c[t0], stop_vs_atr=r.width/atr20, atr20=atr20,
        vol_t0=v[t0]/v[t0-20:t0].mean(),
    ))
s = pd.concat([s.reset_index(drop=True), pd.DataFrame(feats)], axis=1)

def struct(r):
    if r.ret60_pre > 0.60 or r.nlim20 >= 2 or r.box60 > 0.60: return "加速末端"
    if r.box60 <= 0.35 and r.ret60_pre <= 0.30: return "平台型"
    return "普通"
s["struct"] = s.apply(struct, axis=1)
s["era"] = np.where(s.date.dt.year <= 2016, "2009-2016", "2017-2026")
s.to_csv(os.path.join(BASE, "strict_features.csv"), index=False)

def max_consec_loss(x):
    m = cur = 0
    for v in x:
        cur = cur+1 if v <= 0 else 0
        m = max(m, cur)
    return m

def boot_ci(df, col="r_trail", B=2000):
    """block bootstrap by calendar month (signals cluster in time)"""
    df = df.assign(ym=df.date.dt.to_period("M").astype(str))
    groups = [g[col].values for _, g in df.groupby("ym")]
    if len(groups) < 5: return (np.nan, np.nan)
    means = []
    for _ in range(B):
        pick = rng.integers(0, len(groups), len(groups))
        vals = np.concatenate([groups[i] for i in pick])
        means.append(vals.mean())
    return tuple(np.percentile(means, [2.5, 97.5]))

def stats(df, label):
    if len(df) == 0: return dict(label=label, n=0)
    d = df.sort_values("date")
    lo, hi = boot_ci(d)
    return dict(label=label, n=len(d), hit10=float((d.mfe20>=.10).mean()),
                hit5=float((d.mfe20>=.05).mean()), r_mean=float(d.r_trail.mean()),
                r_med=float(d.r_trail.median()), win=float((d.r_trail>0).mean()),
                mcl=int(max_consec_loss(d.r_trail.values)), ci_lo=float(lo), ci_hi=float(hi),
                r_fixed=float(d.r_fixed.mean()))

out = {}
out["all_raw1327"] = stats(strict_raw.assign(date=strict_raw.date), "严格池原始1327行(含同锚点重复确认)")
out["all"] = stats(s, "全部严格信号(去重)")
for k in ["平台型","普通","加速末端"]:
    out[f"struct_{k}"] = stats(s[s.struct==k], k)
for era in ["2009-2016","2017-2026"]:
    out[f"era_{era}"] = stats(s[s.era==era], era)
    for k in ["平台型","普通","加速末端"]:
        out[f"{era}_{k}"] = stats(s[(s.era==era)&(s.struct==k)], f"{era} {k}")
# feature terciles / bins
bins = {
 "dist_ma60": ([-9,.05,.12,.20,9], ["距MA60<5%","5-12%","12-20%",">20%"]),
 "dist_ma20": ([-9,0,.03,.06,9], ["距MA20<0","0-3%","3-6%",">6%"]),
 "pull_days": ([0,2,4,8,21], ["回踩1-2天","3-4天","5-8天","9-20天"]),
 "ret60_pre": ([-9,.1,.3,.6,9], ["T0前60日<10%","10-30%","30-60%",">60%"]),
 "box60": ([0,.25,.35,.5,9], ["箱体<25%","25-35%","35-50%",">50%"]),
 "breakout": ([0,.02,.04,.07,9], ["突破幅度<2%","2-4%","4-7%",">7%"]),
 "stop_vs_atr": ([0,1,1.5,2,9], ["止损宽/ATR<1","1-1.5","1.5-2",">2"]),
 "vol_t0": ([0,1.2,2,3,9], ["T0量比<1.2","1.2-2","2-3",">3"]),
 "width": ([.03,.035,.04,.045,.05], ["宽度3-3.5%","3.5-4%","4-4.5%","4.5-5%"]),
 "nlim20": ([-1,0,1,2,99], ["涨停0次","1次","2次",">=3次"]),
}
for col,(edges,labels) in bins.items():
    s["_b"] = pd.cut(s[col], edges, labels=labels)
    for lab in labels:
        out[f"{col}_{lab}"] = stats(s[s._b==lab], lab)
s = s.drop(columns=["_b"])

# subjective filter combos
filters = {
 "只留平台型": s.struct=="平台型",
 "剔除加速末端": s.struct!="加速末端",
 "平台+距MA60<12%": (s.struct=="平台型")&(s.dist_ma60<.12),
 "剔加速+距MA60<20%": (s.struct!="加速末端")&(s.dist_ma60<.20),
 "距MA60<12%": s.dist_ma60<.12,
 "距MA20<3%": s.dist_ma20<.03,
 "T0前60日涨幅<30%": s.ret60_pre<.30,
 "平台+回踩>=3天": (s.struct=="平台型")&(s.pull_days>=3),
}
for name, m in filters.items():
    out[f"filter_{name}"] = stats(s[m], name)
    out[f"filter_{name}_late"] = stats(s[m & (s.era=="2017-2026")], name+" 2017后")
    out[f"filter_{name}_early"] = stats(s[m & (s.era=="2009-2016")], name+" 2009-2016")

# year by year
for y, g in s.groupby(s.date.dt.year):
    out[f"year_{y}"] = stats(g, str(y))

json.dump(out, open(os.path.join(BASE,"deep_stats.json"),"w"), ensure_ascii=False, indent=1)
for k,v in out.items():
    if v.get("n"):
        print(f"{v['label']:28s} n={v['n']:5d} hit10={v['hit10']*100:5.1f}% R={v['r_mean']:+.3f} "
              f"CI[{v['ci_lo']:+.3f},{v['ci_hi']:+.3f}] med={v['r_med']:+.2f} win={v['win']*100:.0f}% mcl={v['mcl']}")
