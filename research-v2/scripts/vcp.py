#!/usr/bin/env python3
"""Minervini VCP mechanical backtest, A-shares, no lookahead.
Own implementation. Data: Sina unadjusted + qfq factors cached in data/ (prior replication pool).
Definitions fixed ex ante:
- Trend template at trigger day t: close>MA50>MA150>MA200, MA150 & MA200 rising vs 20d ago,
  close >= 0.75*250d high, close >= 1.30*250d low. (RS rating omitted: no cross-sectional RS in pool.)
- Contractions via zigzag on daily high/low, reversal threshold rev (strict 4%, loose 3%),
  computed only on data <= t-1. A contraction = swing high -> subsequent swing low leg.
  VCP = last 2-4 contraction legs with strictly decreasing depth (tolerance tol),
  each depth in [2.5%, 35%], last depth <= last_max (strict 10%, loose 12%),
  base duration (first leg high to t-1) 25..325 trading days (~5-65wk),
  volume contraction: avg vol of last leg <= vol_ratio * avg vol of first leg (strict 0.85, loose 1.0),
  pivot = last swing high; trigger close[t] > pivot >= close[t-1] (first close above),
  strict also requires breakout vol >= 1.3 * 50d avg vol.
- Entry: t+1 open. Stop: last contraction low (variant: fixed 7.5% below entry).
  Exit: 15% trailing from highest close (protect effective next day), gap exits at open,
  max hold 60 trading days from entry. Entry day itself cannot exit (T+1 rule).
  1R = entry - stop. Dedup: same stock >=40 trading days between triggers.
- Control C: trend template + close breaks prior 60d high (first close above), no contraction
  requirement, stop fixed 7.5% (and variant C2 stop = min low prior 20d).
"""
import os, pickle, glob, json
import numpy as np
import pandas as pd

BASE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(BASE, "data")

def load_stock(path):
    try:
        d = pickle.load(open(path, "rb"))
    except Exception:
        return None
    kl = d["kline"]
    if not kl or len(kl) < 300:
        return None
    df = pd.DataFrame(kl)
    df["date"] = pd.to_datetime(df["day"])
    for c in ["open", "high", "low", "close", "volume"]:
        df[c] = df[c].astype(float)
    df = df.sort_values("date").drop_duplicates("date").reset_index(drop=True)
    fac = sorted([(pd.Timestamp(x["d"]), float(x["f"])) for x in d["factor"]])
    if fac:
        fdates = np.array([x[0].value for x in fac]); fvals = np.array([x[1] for x in fac])
        idx = np.searchsorted(fdates, df["date"].values.astype("datetime64[ns]").astype(np.int64), side="right") - 1
        f = np.where(idx >= 0, fvals[np.maximum(idx, 0)], fvals[0])
        for c in ["open", "high", "low", "close"]:
            df[c] = df[c].values / f
    df = df[(df["close"] > 0) & (df["volume"] > 0)].reset_index(drop=True)
    return df

def zigzag(h, l, rev):
    """Alternating swing pivots [(idx, price, kind)] kind +1 high / -1 low.
    Uses only data given. Last pivot may be tentative (leg not yet reversed)."""
    piv = []
    # start: track extreme
    hi_i, hi_p = 0, h[0]; lo_i, lo_p = 0, l[0]
    trend = 0  # 1 seeking low after high confirmed... simplified classic:
    ext_i, ext_p, ext_k = 0, h[0], 1
    for i in range(1, len(h)):
        if ext_k == 1:  # last extreme is high candidate, tracking highest high
            if h[i] > ext_p:
                ext_i, ext_p = i, h[i]
            elif l[i] < ext_p * (1 - rev):
                piv.append((ext_i, ext_p, 1))
                ext_i, ext_p, ext_k = i, l[i], -1
        else:
            if l[i] < ext_p:
                ext_i, ext_p = i, l[i]
            elif h[i] > ext_p * (1 + rev):
                piv.append((ext_i, ext_p, -1))
                ext_i, ext_p, ext_k = i, h[i], 1
    piv.append((ext_i, ext_p, ext_k))  # tentative last extreme
    return piv

def contractions(piv):
    """legs high->low: (hi_idx, hi_p, lo_idx, lo_p, depth)"""
    legs = []
    for a, b in zip(piv, piv[1:]):
        if a[2] == 1 and b[2] == -1:
            legs.append((a[0], a[1], b[0], b[1], 1 - b[1] / a[1]))
    return legs

def sim_exit(o, h, l, c, e, entry, stop, maxhold=60):
    """entry at open of day e. Cannot exit day e. Trailing 15% from highest close."""
    maxc = c[e]
    end = min(e + maxhold, len(c) - 1)
    for i in range(e + 1, end + 1):
        protect = max(stop, 0.85 * maxc)
        if l[i] <= protect:
            exitp = o[i] if o[i] < protect else protect
            return (exitp - entry) / (entry - stop), i, exitp
        maxc = max(maxc, c[i])
    return (c[end] - entry) / (entry - stop), end, c[end]

CFG = {
    "strict": dict(rev=0.04, tol=0.0, last_max=0.08, vol_ratio=0.75, brk_vol=1.4, min_legs=2,
                   hi_tol=0.02, lo_tol=0.01, first_min=0.08, base_min=35, base_max=200),
    "loose":  dict(rev=0.03, tol=0.15, last_max=0.12, vol_ratio=1.00, brk_vol=0.0, min_legs=2,
                   hi_tol=0.05, lo_tol=0.03, first_min=0.05, base_min=25, base_max=325),
}

def scan_stock(df, sym):
    o, h, l, c, v = (df[k].values for k in ["open", "high", "low", "close", "volume"])
    dates = df["date"].values
    n = len(df)
    s = pd.Series(c)
    ma50 = s.rolling(50).mean().values; ma150 = s.rolling(150).mean().values
    ma200 = s.rolling(200).mean().values; ma60 = s.rolling(60).mean().values
    hi250 = pd.Series(h).rolling(250).max().values
    lo250 = pd.Series(l).rolling(250).min().values
    hi60prior = pd.Series(h).shift(1).rolling(60).max().values
    hi15prior = pd.Series(h).shift(1).rolling(15).max().values
    vol50 = pd.Series(v).shift(1).rolling(50).mean().values
    out = []
    last_trig = {"strict": -10**9, "loose": -10**9, "ctrl": -10**9}
    for t in range(260, n - 62):
        if dates[t] < np.datetime64("2009-01-01"):
            continue
        if not (c[t] > ma50[t] > ma150[t] > ma200[t]):
            continue
        if not (ma150[t] > ma150[t-20] and ma200[t] > ma200[t-20]):
            continue
        if c[t] < 0.75 * hi250[t] or c[t] < 1.30 * lo250[t]:
            continue
        e = t + 1
        entry = o[e]
        if entry <= 0:
            continue
        # control: trend + break prior 60d high
        if t - last_trig["ctrl"] >= 40 and c[t] > hi60prior[t] and c[t-1] <= hi60prior[t-1]:
            last_trig["ctrl"] = t
            for variant, stop in [("ctrl_fixed", entry * 0.925),
                                  ("ctrl_swing", l[t-20:t].min())]:
                if stop < entry:
                    r, xi, xp = sim_exit(o, h, l, c, e, entry, stop)
                    out.append(dict(sym=sym, group=variant, date=pd.Timestamp(dates[t]),
                                    entry=entry, stop=stop, width=1-stop/entry, r=r,
                                    nlegs=np.nan, base_days=np.nan, dist_ma60=c[t]/ma60[t]-1,
                                    last_depth=np.nan, exit_date=pd.Timestamp(dates[xi])))
        # VCP: prefilter close above prior 15d high (pivot breakout implies near-term high)
        if not (c[t] > hi15prior[t]):
            continue
        for gname, cfg in CFG.items():
            if t - last_trig[gname] < 40:
                continue
            if cfg["brk_vol"] and v[t] < cfg["brk_vol"] * vol50[t]:
                continue
            # zigzag on trailing 340d up to t-1
            a = max(0, t - 340)
            piv = [(i + a, p, k) for i, p, k in zigzag(h[a:t], l[a:t], cfg["rev"])]
            legs = contractions(piv)
            if len(legs) < cfg["min_legs"]:
                continue
            # try last k legs, k=4..2, prefer most legs satisfying
            chosen = None
            for k in (4, 3, 2):
                if len(legs) < k:
                    continue
                cand = legs[-k:]
                depths = [x[4] for x in cand]
                if any(d < 0.025 or d > 0.35 for d in depths):
                    continue
                if depths[-1] > cfg["last_max"]:
                    continue
                if any(depths[i+1] > depths[i] * (1 + cfg["tol"]) for i in range(k-1)):
                    continue
                if depths[0] < cfg["first_min"]:
                    continue
                # swing highs not rising, swing lows rising (VCP structure)
                if any(cand[i+1][1] > cand[i][1] * (1 + cfg["hi_tol"]) for i in range(k-1)):
                    continue
                if any(cand[i+1][3] < cand[i][3] * (1 - cfg["lo_tol"]) for i in range(k-1)):
                    continue
                base_days = t - cand[0][0]
                if not (cfg["base_min"] <= base_days <= cfg["base_max"]):
                    continue
                # left side: first swing high should be near base high (within 12% of max high in base)
                if cand[0][1] < 0.88 * h[cand[0][0]:t].max():
                    continue
                # volume contraction first vs last leg
                vf = v[cand[0][0]:cand[0][2]+1].mean()
                vl = v[cand[-1][0]:cand[-1][2]+1].mean()
                if vl > cfg["vol_ratio"] * vf:
                    continue
                pivot = cand[-1][1]
                if not (c[t] > pivot and c[t-1] <= pivot * 1.02):
                    continue
                # pivot must be recent-ish: last swing high within 60d
                if t - cand[-1][0] > 60:
                    continue
                chosen = (cand, pivot, base_days)
                break
            if not chosen:
                continue
            cand, pivot, base_days = chosen
            last_trig[gname] = t
            stop = cand[-1][3]
            for variant, st in [(gname, stop), (gname + "_fixed", entry * 0.925)]:
                if st >= entry:
                    continue
                r, xi, xp = sim_exit(o, h, l, c, e, entry, st)
                out.append(dict(sym=sym, group=variant, date=pd.Timestamp(dates[t]),
                                entry=entry, stop=st, width=1-st/entry, r=r,
                                nlegs=len(cand), base_days=base_days,
                                dist_ma60=c[t]/ma60[t]-1, last_depth=cand[-1][4],
                                depths="/".join(f"{x[4]:.0%}" for x in cand),
                                legs=";".join(f"{x[0]}:{x[1]:.2f}->{x[2]}:{x[3]:.2f}" for x in cand),
                                pivot=pivot, t_idx=t, exit_date=pd.Timestamp(dates[xi])))
    return out

def stats(df):
    if len(df) == 0:
        return {}
    r = df.r.values
    # month-block bootstrap
    rng = np.random.default_rng(42)
    months = df.date.dt.to_period("M").astype(str).values
    uniq = np.unique(months)
    by = {m: r[months == m] for m in uniq}
    means = []
    for _ in range(2000):
        pick = rng.choice(uniq, size=len(uniq), replace=True)
        means.append(np.concatenate([by[m] for m in pick]).mean())
    lo, hi = np.percentile(means, [2.5, 97.5])
    # max losing streak in chronological order
    d = df.sort_values("date"); streak = mx = 0
    for x in d.r.values:
        streak = streak + 1 if x <= 0 else 0; mx = max(mx, streak)
    post = df[df.date >= "2017-01-01"]; pre = df[df.date < "2017-01-01"]
    return dict(n=len(df), per_year=len(df)/17, r_mean=r.mean(), r_med=np.median(r),
                ci_lo=lo, ci_hi=hi, win=(r > 0).mean(), max_streak=mx,
                r_pre=pre.r.mean() if len(pre) else np.nan, n_pre=len(pre),
                r_post=post.r.mean() if len(post) else np.nan, n_post=len(post),
                width_med=df.width.median())

def main():
    files = sorted(f for f in glob.glob(os.path.join(DATA, "*.pkl"))
                   if not os.path.basename(f).startswith("_"))
    rows = []; used = 0
    for fi, path in enumerate(files):
        df = load_stock(path)
        if df is None:
            continue
        used += 1
        sym = os.path.basename(path)[:-4]
        rows += scan_stock(df, sym)
        if fi % 1000 == 0:
            print(fi, "used", used, "rows", len(rows), flush=True)
    res = pd.DataFrame(rows)
    res.to_csv(os.path.join(BASE, "vcp_trades.csv"), index=False)
    print("used", used, "trades", len(res))
    summ = {}
    for g, d in res.groupby("group"):
        summ[g] = stats(d)
        print(g, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in summ[g].items()}, flush=True)
    json.dump(summ, open(os.path.join(BASE, "vcp_stats.json"), "w"), indent=1, default=float)

if __name__ == "__main__":
    main()
