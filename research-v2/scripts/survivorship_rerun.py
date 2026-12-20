#!/usr/bin/env python3
"""Survivorship-bias rerun: frozen 3-pattern definitions (daily/signals.py)
on expanded universe = original data/ + data_delisted/ (delisted + current ST).

Caliber A (comparable): full 60-bar future window required, as original
backtests. Caliber B (task): signals whose window is truncated by delisting
are included and settled at last tradable close (delisting-period bars are
in the kline). Still-listed stocks keep the full-window rule in both, so no
censoring asymmetry. Entry/exit sims replicate originals:
 platform: entry=c[t1], stop=P, exit from t1+1, protect=max(P,.85*maxc), 60d
 trough:   entry=o[T+1], stop=20d low, exit incl buy day, 60d
 vcp:      entry=o[t+1], stop=contraction low (+fixed 7.5% variant),
           cannot exit entry day, 60d
Gap-through-stop exits at open (suspension reopen gap included).
Market index (trough RS denominator) rebuilt from expanded universe."""
import os, sys, glob, json, pickle
import numpy as np, pandas as pd
from multiprocessing import Pool

BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(BASE, "daily"))
import signals as S

def sim(o, h, l, c, start, entry, stop, maxhold=60, first_exit=None):
    """Returns (r, exit_i, exit_p, truncated)."""
    n = len(c)
    end = min(start + maxhold - 1, n - 1) if first_exit is None else min(first_exit + maxhold - 1, n - 1)
    # platform/vcp: start=entry bar, exits start+1..start+60 -> handled by caller params
    maxc = entry
    for i in range(start, end + 1):
        protect = max(stop, 0.85 * maxc)
        if l[i] <= protect:
            xp = o[i] if o[i] < protect else protect
            return (xp - entry) / (entry - stop), i, xp, False
        maxc = max(maxc, c[i])
    return (c[end] - entry) / (entry - stop), end, c[end], end < start + maxhold - 1


def trough_fast(df, sym, midx):
    """signals.trough_scan verbatim except vectorized rs lookup and
    days_below precompute (validated identical output)."""
    o, h, l, c, v = (df[k].values for k in ["open", "high", "low", "close", "volume"])
    dates = df["date"].values; n = len(df)
    if n < 130:
        return [], None
    ma20 = pd.Series(c).rolling(20).mean().values
    ma60 = pd.Series(c).rolling(60).mean().values
    hi60 = pd.Series(h).shift(1).rolling(60).max().values
    vol20 = pd.Series(v).shift(1).rolling(20).mean().values
    below15 = pd.Series((c < ma20).astype(float)).shift(1).rolling(15).sum().values
    midx_arr = df["date"].map(midx).values.astype(float)
    rs = c / midx_arr
    rs_hi60 = pd.Series(rs).shift(1).rolling(60).max().values
    above = np.where(c >= ma60, np.arange(n), -1)
    last_above = np.maximum.accumulate(above)
    sigs, last = [], -10**9
    for T in range(80, n):
        if dates[T] < np.datetime64("2009-01-01"):
            continue
        if not np.isfinite(ma60[T]) or not np.isfinite(hi60[T]):
            continue
        dd = c[T] / hi60[T] - 1
        if dd > -0.25 or c[T] > ma60[T] * 1.03:
            continue
        if not (c[T] > ma20[T] and c[T-1] <= ma20[T-1]):
            continue
        if below15[T] < 10:
            continue
        volr = v[T] / vol20[T]; volr3 = v[T-2:T+1].mean() / vol20[T]
        main, variant = volr >= 1.2, volr3 >= 1.1
        if not (main or variant):
            continue
        if T - last < 20:
            continue
        stop = l[T-19:T+1].min()
        if T + 1 < n and o[T+1] <= stop:
            continue
        last = T
        if not main:
            continue
        days_below = T - last_above[T] if last_above[T] >= 0 else T
        rs_dd = rs[T] / rs_hi60[T] - 1 if np.isfinite(rs_hi60[T]) else np.nan
        if days_below >= 60 and rs_dd > -0.15 and volr < 2:
            sigs.append(dict(sym=sym, date=pd.Timestamp(dates[T]), T=int(T),
                             close=float(c[T]), stop=float(stop), dd=float(dd),
                             volr=float(volr), rs_dd60=float(rs_dd),
                             days_below60=int(days_below),
                             dist_ma60=float(c[T] / ma60[T] - 1),
                             pending_buy=bool(T == n - 1)))
    return sigs, None

def process(args):
    path, group, midx_items, midx_orig_items = args
    sym = os.path.basename(path)[:-4]
    raw, fac = S.load_raw(path)
    if raw is None:
        return sym, group, [], None
    df200 = S.qfq_df(raw, fac, min_bars=200)
    if df200 is None:
        return sym, group, [], ("short", len(raw))
    df300 = df200 if len(df200) >= 300 else None  # qfq_df min_bars is only a gate
    last_date = str(df200.date.iloc[-1].date())
    out = []
    o, h, l, c = (df200[k].values for k in ["open", "high", "low", "close"])
    n = len(df200)
    # platform
    cand = S.platform_candidates(df200, sym)
    if cand:
        bal = S.platform_balanced(pd.DataFrame(cand))
        for _, r in bal.iterrows():
            t1, E, P = int(r.t1), float(r.E), float(r.P)
            # exits t1+1..t1+60
            rr, xi, xp, trunc = sim(o, h, l, c, t1 + 1, E, P, maxhold=60)
            out.append(dict(pattern="platform", sym=sym, group=group,
                            date=r.date, entry=E, stop=P, width=(E - P) / E,
                            r=rr, exit_date=df200.date.iloc[xi], trunc=trunc,
                            full_window=(t1 + 60 <= n - 1), last_date=last_date))
    # trough
    for pat_name, items in [("trough", midx_items), ("trough_origmkt", midx_orig_items)]:
     midx = pd.Series({pd.Timestamp(k): v for k, v in items})
     sigs, _ = trough_fast(df200, sym, midx)
     for s in sigs:
         T = s["T"]
         if T + 1 >= n:
             continue
         E = o[T + 1]; stop = s["stop"]
         if E <= stop:
             continue
         rr, xi, xp, trunc = sim(o, h, l, c, T + 1, E, stop, maxhold=60)
         out.append(dict(pattern=pat_name, sym=sym, group=group,
                         date=s["date"], entry=float(E), stop=float(stop),
                         width=(E - stop) / E, r=rr,
                         exit_date=df200.date.iloc[xi], trunc=trunc,
                         full_window=(T + 60 <= n - 1), last_date=last_date))
    # vcp
    if df300 is not None:
        o3, h3, l3, c3 = (df300[k].values for k in ["open", "high", "low", "close"])
        n3 = len(df300)
        for s in S.vcp_scan(df300, sym):
            t = s["t"]
            if t + 1 >= n3:
                continue
            E = o3[t + 1]
            for variant, stop in [("vcp", s["stop"]), ("vcp_fixed", E * 0.925)]:
                if stop >= E:
                    continue
                # cannot exit entry day; exits e+1..e+60, maxc starts c[e]
                maxc = c3[t + 1]; end = min(t + 61, n3 - 1); rr = None
                for i in range(t + 2, end + 1):
                    protect = max(stop, 0.85 * maxc)
                    if l3[i] <= protect:
                        xp = o3[i] if o3[i] < protect else protect
                        rr = (xp - E) / (E - stop); xi = i; break
                    maxc = max(maxc, c3[i])
                if rr is None:
                    xi = end; rr = (c3[end] - E) / (E - stop)
                out.append(dict(pattern=variant, sym=sym, group=group,
                                date=s["date"], entry=float(E), stop=float(stop),
                                width=1 - stop / E, r=float(rr),
                                exit_date=df300.date.iloc[xi],
                                trunc=(end < t + 61),
                                full_window=(t + 62 <= n3 - 1),
                                last_date=last_date))
    return sym, group, out, ("ok", n, last_date)

def build_market(files):
    """Vectorized equivalent of signals.market_agg + build_market_from_agg."""
    parts = []; chunks = []
    for fi, path in enumerate(files):
        raw, fac = S.load_raw(path)
        df = S.qfq_df(raw, fac, min_bars=200)
        if df is None:
            continue
        c = df.close.values; dates = df.date.values; n = len(df)
        ma60 = pd.Series(c).rolling(60).mean().values
        ret = np.full(n, np.nan); ret[1:] = c[1:] / c[:-1] - 1
        ok = (dates >= np.datetime64("2008-06-01")) & np.isfinite(ret) & (np.abs(ret) < 0.21)
        if not ok.any():
            continue
        r = ret[ok]
        parts.append(pd.DataFrame({
            "date": dates[ok], "ret_sum": r, "ret_cnt": 1,
            "adv_sum": np.where(r != 0, (r > 0).astype(float), 0.0),
            "adv_cnt": (r != 0).astype(int),
            "ab_sum": np.where(np.isfinite(ma60[ok]), (c[ok] > ma60[ok]).astype(float), 0.0),
            "ab_cnt": np.isfinite(ma60[ok]).astype(int)}))
        if len(parts) >= 400:
            chunks.append(pd.concat(parts).groupby("date").sum().reset_index())
            parts = []
            print("market chunk", fi, flush=True)
    if parts:
        chunks.append(pd.concat(parts).groupby("date").sum().reset_index())
    m = pd.concat(chunks).groupby("date").sum().reset_index()
    g = pd.DataFrame({"date": pd.to_datetime(m.date),
                      "ret": m.ret_sum / m.ret_cnt,
                      "adv": m.adv_sum / m.adv_cnt,
                      "breadth60": m.ab_sum / m.ab_cnt,
                      "cnt": m.ret_cnt})
    g = g.sort_values("date").reset_index(drop=True)
    g["idx"] = (1 + g.ret).cumprod() * 1000
    g["ma20"] = g.idx.rolling(20).mean(); g["ma60"] = g.idx.rolling(60).mean()
    g["hi250"] = g.idx.shift(1).rolling(250).max()
    g["dd250"] = g.idx / g.hi250 - 1
    return g

def stats(d):
    if not len(d):
        return dict(n=0)
    d = d.sort_values("date"); r = d.r.values
    streak = mx = 0
    for x in r:
        streak = streak + 1 if x <= 0 else 0; mx = max(mx, streak)
    late = d[d.date.dt.year >= 2017]; early = d[d.date.dt.year <= 2016]
    return dict(n=len(d), r_mean=float(r.mean()), r_med=float(np.median(r)),
                win=float((r > 0).mean()), mcl=int(mx),
                r_early=float(early.r.mean()) if len(early) else np.nan, n_early=len(early),
                r_late=float(late.r.mean()) if len(late) else np.nan, n_late=len(late),
                width_med=float(d.width.median()))

def main():
    orig = sorted(f for f in glob.glob(os.path.join(BASE, "data", "*.pkl"))
                  if not os.path.basename(f).startswith("_"))
    extra = sorted(f for f in glob.glob(os.path.join(BASE, "data_delisted", "*.pkl"))
                   if not os.path.basename(f).startswith("_"))
    univ = json.load(open(os.path.join(BASE, "data_delisted", "_universe.json")))
    st_syms = set(univ["st"]); del_syms = set(univ["delisted"])
    print("orig", len(orig), "extra", len(extra), "st", len(st_syms), "delisted", len(del_syms), flush=True)

    mkt_path = os.path.join(BASE, "survivorship_market.csv")
    if os.path.exists(mkt_path):
        mkt = pd.read_csv(mkt_path, parse_dates=["date"])
    else:
        mkt = build_market(orig + extra)
        mkt.to_csv(mkt_path, index=False)
    midx_items = list(zip(mkt.date.dt.strftime("%Y-%m-%d"), mkt.idx))
    mkt_o_path = os.path.join(BASE, "survivorship_market_orig.csv")
    if os.path.exists(mkt_o_path):
        mkt_o = pd.read_csv(mkt_o_path, parse_dates=["date"])
    else:
        mkt_o = build_market(orig)
        mkt_o.to_csv(mkt_o_path, index=False)
    midx_orig_items = list(zip(mkt_o.date.dt.strftime("%Y-%m-%d"), mkt_o.idx))
    print("market", mkt.date.min(), mkt.date.max(), "cnt2020",
          mkt[mkt.date.dt.year == 2020].cnt.mean(), flush=True)

    jobs = [(p, "orig", midx_items, midx_orig_items) for p in orig]
    for p in extra:
        sym = os.path.basename(p)[:-4]
        jobs.append((p, "st" if sym in st_syms else "delisted", midx_items, midx_orig_items))
    rows, meta = [], {}
    with Pool(4) as pool:
        for i, (sym, group, out, info) in enumerate(pool.imap_unordered(process, jobs, chunksize=20)):
            rows += out; meta[sym] = (group, info)
            if i % 1000 == 0:
                print(i, len(rows), flush=True)
    d = pd.DataFrame(rows)
    d["date"] = pd.to_datetime(d.date); d["exit_date"] = pd.to_datetime(d.exit_date)
    d.to_csv(os.path.join(BASE, "survivorship_signals.csv"), index=False)
    json.dump({k: [v[0], str(v[1])] for k, v in meta.items()},
              open(os.path.join(BASE, "survivorship_meta.json"), "w"))
    print(d.groupby(["pattern", "group"]).size(), flush=True)

    # Caliber A: full window. Caliber B: A + delisted-truncated (last bar < 2026-11-01)
    dA = d[d.full_window]
    dB = d[d.full_window | ((d.group == "delisted") & (d.last_date < "2026-11-01"))]
    summ = {}
    for label, dd in [("A_fullwindow", dA), ("B_delist_settle", dB)]:
        for pat in ["platform", "vcp", "vcp_fixed", "trough", "trough_origmkt"]:
            for grp, sub in [("orig_only", dd[(dd.pattern == pat) & (dd.group == "orig")]),
                             ("expanded", dd[dd.pattern == pat]),
                             ("added_only", dd[(dd.pattern == pat) & (dd.group != "orig")]),
                             ("delisted_only", dd[(dd.pattern == pat) & (dd.group == "delisted")]),
                             ("st_only", dd[(dd.pattern == pat) & (dd.group == "st")])]:
                summ[f"{label}|{pat}|{grp}"] = stats(sub)
                s = summ[f"{label}|{pat}|{grp}"]
                if s["n"]:
                    print(f"{label} {pat:10s} {grp:13s} n={s['n']:4d} R={s['r_mean']:+.3f} "
                          f"win={s['win']*100:.0f}% mcl={s['mcl']} early={s['r_early']:+.3f}({s['n_early']}) "
                          f"late={s['r_late']:+.3f}({s['n_late']})", flush=True)
    json.dump(summ, open(os.path.join(BASE, "survivorship_stats.json"), "w"), indent=1)

if __name__ == "__main__":
    main()
