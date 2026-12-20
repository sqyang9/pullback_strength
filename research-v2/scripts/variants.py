#!/usr/bin/env python3
"""Variant scan: dump all width+pullback candidates with filter metrics,
then evaluate definition variants offline. Own code, Sina data."""
import os, glob, json
import numpy as np, pandas as pd
from replicate import load_stock, rolling_max_prior, outcomes, BASE, DATA

rows = []
files = sorted(glob.glob(os.path.join(DATA, "*.pkl")))
for fi, path in enumerate(files):
    df = load_stock(path)
    if df is None:
        continue
    sym = os.path.basename(path)[:-4]
    o, h, l, c, v = (df[k].values for k in ["open", "high", "low", "close", "volume"])
    dates = df["date"].values
    n = len(df)
    P = rolling_max_prior(h, 60)
    prev_c = np.roll(c, 1); prev_c[0] = c[0]
    tr = np.maximum(h - l, np.maximum(np.abs(h - prev_c), np.abs(l - prev_c))) / prev_c
    rng_ = (h - l) / prev_c
    for t0 in range(80, n - 61):
        if dates[t0] < np.datetime64("2009-01-01"):
            continue
        if not (c[t0] > P[t0] and c[t0 - 1] <= P[t0 - 1]):
            continue
        vol_base = v[t0 - 20:t0].mean()
        tr_base = tr[t0 - 20:t0].mean()
        for t1 in range(t0 + 1, min(t0 + 21, n - 60)):
            E = c[t1]
            if E >= c[t0]:
                continue
            width = (E - P[t0]) / E
            if not (0.03 <= width < 0.05):
                continue
            m20, m60, r20, rf, rt = outcomes(df, t1, E, P[t0])
            rows.append(dict(
                sym=sym, t0=t0, t1=t1, date=pd.Timestamp(dates[t1]), width=width,
                vol3=v[t1 - 2:t1 + 1].mean() / vol_base,
                vol1=v[t1] / vol_base,
                vol5=v[t1 - 4:t1 + 1].mean() / vol_base,
                tr5_pre=tr[t1 - 4:t1 + 1].mean() / tr_base,
                tr5_20=tr[t1 - 4:t1 + 1].mean() / tr[t1 - 19:t1 + 1].mean(),
                rng5=rng_[t1 - 4:t1 + 1].mean() / rng_[t1 - 19:t1 + 1].mean(),
                atr5_20=tr[t1 - 4:t1 + 1].mean() / tr[t1 - 19:t1 + 1].mean(),
                mfe20=m20, mfe60=m60, r_fixed=rf, r_trail=rt))
    if fi % 1000 == 0:
        print(fi, len(rows), flush=True)
cand = pd.DataFrame(rows)
cand.to_csv(os.path.join(BASE, "candidates.csv"), index=False)
print("candidates", len(cand))

def evaluate(mask, label):
    sub = cand[mask].sort_values(["sym", "t1"])
    keep, last = [], {}
    for idx, r in sub.iterrows():
        if r.t0 <= last.get(r.sym, -10**9) + 20:
            continue
        # first confirmation per anchor: skip later t1 of same t0
        keep.append(idx); last[r.sym] = r.t1
    s = cand.loc[keep]
    # dedup same anchor multiple t1 (keep first t1 per sym,t0)
    s = s.sort_values("t1").drop_duplicates(["sym", "t0"])
    early = s[s.date.dt.year <= 2016]; late = s[s.date.dt.year >= 2017]
    print(f"{label:38s} n={len(s):5d} hit5={(s.mfe20>=.05).mean()*100:5.1f} "
          f"hit10={(s.mfe20>=.10).mean()*100:5.1f} hit20_60={(s.mfe60>=.20).mean()*100:5.1f} "
          f"Rtrail={s.r_trail.mean():+.3f} early={early.r_trail.mean():+.3f}({len(early)}) late={late.r_trail.mean():+.3f}({len(late)})")
    return s

evaluate((cand.vol3 <= .75) & (cand.tr5_pre <= .70) & (cand.atr5_20 <= .85), "main vol3/tr_pre/atr")
evaluate((cand.vol1 <= .75) & (cand.tr5_pre <= .70) & (cand.atr5_20 <= .85), "vol1 instead")
evaluate((cand.vol3 <= .75) & (cand.tr5_20 <= .70) & (cand.atr5_20 <= .85), "tr vs own20")
evaluate((cand.vol3 <= .75) & (cand.rng5 <= .70) & (cand.atr5_20 <= .85), "range instead TR")
evaluate((cand.vol3 <= .75) & (cand.tr5_pre <= .70), "drop ATR")
evaluate((cand.vol3 <= .75) & (cand.atr5_20 <= .85), "drop TR")
evaluate((cand.tr5_pre <= .70) & (cand.atr5_20 <= .85), "drop vol")
evaluate(cand.vol3 <= .75, "vol only")
evaluate((cand.vol5 <= .75) & (cand.tr5_pre <= .70) & (cand.atr5_20 <= .85), "vol5")
evaluate((cand.vol3 <= .75) & (cand.tr5_pre <= .80) & (cand.atr5_20 <= .85), "TR<=0.80")
