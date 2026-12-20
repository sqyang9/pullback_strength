#!/usr/bin/env python3
"""Independent replication of sqyang9/pullback_strength core claims.
Own implementation from the repo's .md documentation only; no repo code used.
Data: Sina public unadjusted daily klines + qfq factors (fetch_data.py)."""
import os, pickle, glob, json
import numpy as np
import pandas as pd

BASE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(BASE, "data")
rng = np.random.default_rng(20261218)

def load_stock(path):
    try:
        d = pickle.load(open(path, "rb"))
    except Exception:
        return None
    kl = d["kline"]
    if not kl or len(kl) < 200:
        return None
    df = pd.DataFrame(kl)
    df["date"] = pd.to_datetime(df["day"])
    for c in ["open", "high", "low", "close", "volume"]:
        df[c] = df[c].astype(float)
    df = df.sort_values("date").drop_duplicates("date").reset_index(drop=True)
    # qfq: price_adj = raw / f, f from latest factor date <= bar date (f=1 after last ex-date)
    fac = sorted([(pd.Timestamp(x["d"]), float(x["f"])) for x in d["factor"]])
    if fac:
        fdates = np.array([x[0].value for x in fac])
        fvals = np.array([x[1] for x in fac])
        idx = np.searchsorted(fdates, df["date"].values.astype("datetime64[ns]").astype(np.int64), side="right") - 1
        f = np.where(idx >= 0, fvals[np.maximum(idx, 0)], fvals[0])
        # bars before earliest factor date: use earliest factor (approx)
        for c in ["open", "high", "low", "close"]:
            df[c] = df[c].values / f
    df = df[(df["close"] > 0) & (df["volume"] > 0)].reset_index(drop=True)
    return df

def rolling_max_prior(x, w=60):
    s = pd.Series(x)
    return s.shift(1).rolling(w).max().values

def find_signals(df, strict=True):
    o, h, l, c, v = (df[k].values for k in ["open", "high", "low", "close", "volume"])
    dates = df["date"].values
    n = len(df)
    P = rolling_max_prior(h, 60)
    prev_c = np.roll(c, 1); prev_c[0] = c[0]
    tr = np.maximum(h - l, np.maximum(np.abs(h - prev_c), np.abs(l - prev_c))) / prev_c
    # cumulative sums for window means
    def wmean(x, a, b):  # mean x[a:b]
        return x[a:b].mean() if b > a else np.nan
    sigs = []
    last_t1 = -10**9
    for t0 in range(80, n - 61):
        if dates[t0] < np.datetime64("2009-01-01"):
            continue
        if not (c[t0] > P[t0] and c[t0 - 1] <= P[t0 - 1]):
            continue
        if t0 <= last_t1 + 20:
            continue
        vol_base = wmean(v, t0 - 20, t0)
        tr_base = wmean(tr, t0 - 20, t0)
        for t1 in range(t0 + 1, min(t0 + 21, n - 60)):
            E = c[t1]
            if E >= c[t0]:
                continue
            width = (E - P[t0]) / E
            if not (0.03 <= width < 0.05):
                continue
            if strict:
                vol_r = wmean(v, t1 - 2, t1 + 1) / vol_base
                tr_r = wmean(tr, t1 - 4, t1 + 1) / tr_base
                atr_r = wmean(tr, t1 - 4, t1 + 1) / wmean(tr, t1 - 19, t1 + 1)
                if not (vol_r <= 0.75 and tr_r <= 0.70 and atr_r <= 0.85):
                    continue
            sigs.append(dict(t0=t0, t1=t1, P=P[t0], E=E, width=width,
                             date=pd.Timestamp(dates[t1])))
            last_t1 = t1
            break
    return sigs

def outcomes(df, t1, E, P):
    o, h, l, c = (df[k].values for k in ["open", "high", "low", "close"])
    mfe20 = h[t1 + 1:t1 + 21].max() / E - 1
    mfe60 = h[t1 + 1:t1 + 61].max() / E - 1
    ret20 = c[t1 + 20] / E - 1
    # fixed stop
    def sim(trailing):
        maxc = E
        for i in range(t1 + 1, t1 + 61):
            protect = max(P, 0.85 * maxc) if trailing else P
            if l[i] <= protect:
                exitp = o[i] if o[i] < protect else protect
                return (exitp - E) / (E - P)
            maxc = max(maxc, c[i])
        return (c[t1 + 60] - E) / (E - P)
    return mfe20, mfe60, ret20, sim(False), sim(True)

def main():
    files = sorted(glob.glob(os.path.join(DATA, "*.pkl")))
    files = [f for f in files if not os.path.basename(f).startswith("_")]
    print("stock files", len(files), flush=True)
    rows, loose_rows, pool = [], [], []  # pool: (df, valid index array) for random baseline
    used = 0
    for fi, path in enumerate(files):
        df = load_stock(path)
        if df is None:
            continue
        used += 1
        sym = os.path.basename(path)[:-4]
        for strict, acc in [(True, rows), (False, loose_rows)]:
            for s in find_signals(df, strict=strict):
                m20, m60, r20, rf, rt = outcomes(df, s["t1"], s["E"], s["P"])
                acc.append(dict(sym=sym, date=s["date"], width=s["width"],
                                mfe20=m20, mfe60=m60, ret20=r20, r_fixed=rf, r_trail=rt))
        # random baseline pool: bars 2009+ with 60 future bars
        idx = np.where((df["date"].values >= np.datetime64("2009-01-01")) &
                       (np.arange(len(df)) < len(df) - 60) & (np.arange(len(df)) >= 80))[0]
        if len(idx):
            pool.append((df, idx))
        if fi % 1000 == 0:
            print(fi, "signals", len(rows), flush=True)
    sig = pd.DataFrame(rows); loose = pd.DataFrame(loose_rows)
    sig.to_pickle(os.path.join(BASE, "signals.pkl"))
    loose.to_pickle(os.path.join(BASE, "signals_loose.pkl"))
    # random baseline, 196080 draws proportional to pool size
    total = sum(len(i) for _, i in pool)
    N = 196080
    picks = rng.choice(total, size=N, replace=True)
    bounds = np.cumsum([len(i) for _, i in pool])
    m20s, m60s = [], []
    order = np.argsort(picks)
    sorted_picks = picks[order]
    stock_of = np.searchsorted(bounds, sorted_picks, side="right")
    for si in np.unique(stock_of):
        df, idx = pool[si]
        local = sorted_picks[stock_of == si] - (bounds[si - 1] if si else 0)
        bars = idx[local]
        h, c = df["high"].values, df["close"].values
        for b in bars:
            m20s.append(h[b + 1:b + 21].max() / c[b] - 1)
            m60s.append(h[b + 1:b + 61].max() / c[b] - 1)
    rnd = pd.DataFrame({"mfe20": m20s, "mfe60": m60s})
    rnd.to_pickle(os.path.join(BASE, "random.pkl"))

    def stats(df, label):
        return dict(label=label, n=len(df),
                    hit5=(df.mfe20 >= 0.05).mean() * 100,
                    hit10=(df.mfe20 >= 0.10).mean() * 100,
                    hit20_60=(df.mfe60 >= 0.20).mean() * 100,
                    mfe60_mean=df.mfe60.mean() * 100)
    out = {"stocks_used": used,
           "strict": stats(sig, "strict"), "loose": stats(loose, "loose"),
           "random": stats(rnd, "random")}
    for name, a, b in [("2009-2016", "2009", "2016"), ("2017-2026", "2017", "2026")]:
        sub = sig[(sig.date.dt.year >= int(a)) & (sig.date.dt.year <= int(b))]
        out[name] = dict(n=len(sub), r_fixed=sub.r_fixed.mean(), r_trail=sub.r_trail.mean(),
                         hit10=(sub.mfe20 >= 0.10).mean() * 100)
    out["all_r"] = dict(r_fixed=sig.r_fixed.mean(), r_trail=sig.r_trail.mean(),
                        ret20_pos=(sig.ret20 > 0).mean() * 100)
    print(json.dumps(out, indent=1, default=float))
    json.dump(out, open(os.path.join(BASE, "results.json"), "w"), indent=1, default=float)

if __name__ == "__main__":
    main()
