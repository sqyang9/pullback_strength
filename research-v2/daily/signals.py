#!/usr/bin/env python3
"""Shared signal definitions for daily scan — identical to backtest calibers.

Platform balanced: expand_scan.scan(win=60) candidate generation +
  score.py balanced filter + dedup_df (dedup within subset).
VCP strict: vcp.scan_stock strict group (40d dedup), trigger incl. 1.02 tol.
Trough final: trough.py main pool (dedup BEFORE final filter, 20d spacing)
  + trough2 final filter (days_below_ma60>=60, rs_dd60>-0.15, volr<2).
Data: raw unadjusted bars + Sina qfq factors; price_adj = raw / f.
Incremental update refetches factor list + latest bars and recomputes qfq
from raw, so ex-dividend days never splice raw onto adjusted history.
"""
import os, pickle, json, re, time, urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
import numpy as np, pandas as pd

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(BASE, "data")
HDR = {"Referer": "https://finance.sina.com.cn", "User-Agent": "Mozilla/5.0"}

# ---------------- data layer ----------------

def qfq_df(raw, factor, min_bars=200):
    if raw is None or len(raw) < min_bars:
        return None
    df = pd.DataFrame(raw)
    df["date"] = pd.to_datetime(df["day"])
    for c in ["open", "high", "low", "close", "volume"]:
        df[c] = df[c].astype(float)
    df = df.sort_values("date").drop_duplicates("date").reset_index(drop=True)
    fac = sorted([(pd.Timestamp(x["d"]), float(x["f"])) for x in factor])
    if fac:
        fd = np.array([x[0].value for x in fac]); fv = np.array([x[1] for x in fac])
        idx = np.searchsorted(fd, df["date"].values.astype("datetime64[ns]").astype(np.int64),
                              side="right") - 1
        f = np.where(idx >= 0, fv[np.maximum(idx, 0)], fv[0])
        for c in ["open", "high", "low", "close"]:
            df[c] = df[c].values / f
    return df[(df["close"] > 0) & (df["volume"] > 0)].reset_index(drop=True)

def load_raw(path):
    try:
        with open(path, "rb") as fh:
            d = pickle.load(fh)
        return d["kline"], d["factor"]
    except Exception:
        return None, None

def _get(url, tries=3):
    for i in range(tries):
        try:
            req = urllib.request.Request(url, headers=HDR)
            with urllib.request.urlopen(req, timeout=30) as r:
                return r.read().decode("utf-8", "ignore")
        except Exception:
            if i == tries - 1:
                raise
            time.sleep(1.2 * (i + 1))

def update_one(sym):
    """Fetch latest 60 raw bars + full factor list; merge into pkl.
    Returns (sym, status, last_date_str). Factor refetch makes qfq
    recomputation exact after ex-dividend events."""
    path = os.path.join(DATA, sym + ".pkl")
    raw, fac = load_raw(path)
    if raw is None:
        return sym, "no_local", None
    kurl = ("https://money.finance.sina.com.cn/quotes_service/api/json_v2.php/"
            f"CN_MarketData.getKLineData?symbol={sym}&scale=240&ma=no&datalen=60")
    kl = json.loads(_get(kurl))
    furl = f"https://finance.sina.com.cn/realstock/company/{sym}/qfq.js"
    m = re.search(r"\{.*\}", _get(furl), re.S)
    new_fac = json.loads(m.group(0))["data"] if m else fac
    by_day = {r["day"]: r for r in raw}
    changed = False
    for r in kl or []:
        if by_day.get(r["day"]) != r:
            by_day[r["day"]] = r; changed = True
    if new_fac != fac:
        changed = True
    merged = [by_day[d] for d in sorted(by_day)]
    if changed:
        # atomic replace: a killed run must never leave a truncated pkl
        # (load_raw would silently drop that stock from the pool)
        tmp = path + f".tmp{os.getpid()}.{sym}"
        with open(tmp, "wb") as fh:
            pickle.dump({"kline": merged, "factor": new_fac}, fh)
        os.replace(tmp, path)
    return sym, ("updated" if changed else "same"), merged[-1]["day"] if merged else None

def update_universe(syms, workers=16):
    res, fail = {}, []
    prog_path = os.path.join(BASE, "daily", "update_progress.json")
    def checkpoint(done):
        try:
            tmp = prog_path + ".tmp"
            with open(tmp, "w") as fh:
                json.dump({"done": done, "total": len(syms),
                           "fail": len(fail),
                           "ts": time.strftime("%Y-%m-%dT%H:%M:%S%z")}, fh)
            os.replace(tmp, prog_path)
        except Exception:
            pass
    checkpoint(0)
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(update_one, s): s for s in syms}
        for fut in as_completed(futs):
            try:
                sym, status, last = fut.result()
                res[sym] = (status, last)
            except Exception as e:
                fail.append((futs[fut], str(e)[:120]))
            if (len(res) + len(fail)) % 500 == 0:
                checkpoint(len(res) + len(fail))
    checkpoint(len(res) + len(fail))
    return res, fail

def fetch_csi_all(cache_path=None):
    """CSI All Share (000985) daily bars from Tencent public kline API.
    Sina's sh000985 series is stale (ends 2016). Cached + merged locally."""
    url = ("https://web.ifzq.gtimg.cn/appstock/app/kline/kline"
           "?param=sh000985,day,,,640")
    req = urllib.request.Request(url, headers={**HDR, "Referer": "https://gu.qq.com/"})
    with urllib.request.urlopen(req, timeout=30) as r:
        payload = json.loads(r.read().decode("utf-8", "ignore"))
    rows = payload["data"]["sh000985"]["day"]
    df = pd.DataFrame(rows, columns=["date", "open", "close", "high", "low", "volume"])
    df["date"] = pd.to_datetime(df["date"])
    for c in ["open", "close", "high", "low", "volume"]:
        df[c] = df[c].astype(float)
    if cache_path and os.path.exists(cache_path):
        old = pd.read_csv(cache_path, parse_dates=["date"])
        df = pd.concat([old, df]).drop_duplicates("date", keep="last")
    df = df.sort_values("date").reset_index(drop=True)
    if cache_path:
        df.to_csv(cache_path, index=False)
    df["ma20"] = df.close.rolling(20).mean()
    df["ma60"] = df.close.rolling(60).mean()
    df["hi250"] = df.high.shift(1).rolling(250).max()
    df["dd250"] = df.close / df.hi250 - 1
    df["ret"] = df.close.pct_change()
    return df

def stock_names():
    try:
        rows = json.load(open(os.path.join(DATA, "_list.json")))
        return {r["symbol"]: r["name"] for r in rows}
    except Exception:
        return {}

# ---------------- market (trough2_features.build_market caliber) ----------------

def market_rows(df):
    c = df.close.values; dates = df.date.values; n = len(df)
    ma60 = pd.Series(c).rolling(60).mean().values
    ret = np.full(n, np.nan); ret[1:] = c[1:] / c[:-1] - 1
    out = []
    for i in range(1, n):
        if dates[i] < np.datetime64("2008-06-01"):
            continue
        if not np.isfinite(ret[i]) or abs(ret[i]) >= 0.21:
            continue
        out.append((str(pd.Timestamp(dates[i]).date()), ret[i],
                    1.0 if ret[i] > 0 else (0.0 if ret[i] < 0 else np.nan),
                    1.0 if (np.isfinite(ma60[i]) and c[i] > ma60[i])
                    else (0.0 if np.isfinite(ma60[i]) else np.nan)))
    return out

def build_market_from_rows(rows):
    m = pd.DataFrame(rows, columns=["date", "ret", "adv", "above60"])
    g = m.groupby("date").agg(ret=("ret", "mean"), adv=("adv", "mean"),
                              breadth60=("above60", "mean"),
                              cnt=("ret", "size")).reset_index()
    g["date"] = pd.to_datetime(g.date); g = g.sort_values("date").reset_index(drop=True)
    g["idx"] = (1 + g.ret).cumprod() * 1000
    g["ma20"] = g.idx.rolling(20).mean(); g["ma60"] = g.idx.rolling(60).mean()
    g["hi250"] = g.idx.shift(1).rolling(250).max()
    g["dd250"] = g.idx / g.hi250 - 1
    return g

def market_agg(df):
    """Per-date partial sums (memory-light equivalent of market_rows)."""
    c = df.close.values; dates = df.date.values; n = len(df)
    ma60 = pd.Series(c).rolling(60).mean().values
    ret = np.full(n, np.nan); ret[1:] = c[1:] / c[:-1] - 1
    agg = {}
    for i in range(1, n):
        if dates[i] < np.datetime64("2008-06-01"):
            continue
        if not np.isfinite(ret[i]) or abs(ret[i]) >= 0.21:
            continue
        k = str(pd.Timestamp(dates[i]).date())
        a = agg.setdefault(k, [0.0, 0, 0.0, 0, 0.0, 0])
        a[0] += ret[i]; a[1] += 1
        if ret[i] != 0:
            a[2] += 1.0 if ret[i] > 0 else 0.0; a[3] += 1
        if np.isfinite(ma60[i]):
            a[4] += 1.0 if c[i] > ma60[i] else 0.0; a[5] += 1
    return agg

def build_market_from_agg(agg):
    rows = [dict(date=k, ret=v[0] / v[1], adv=v[2] / v[3] if v[3] else np.nan,
                 breadth60=v[4] / v[5] if v[5] else np.nan, cnt=v[1])
            for k, v in sorted(agg.items())]
    g = pd.DataFrame(rows)
    g["date"] = pd.to_datetime(g.date); g = g.sort_values("date").reset_index(drop=True)
    g["idx"] = (1 + g.ret).cumprod() * 1000
    g["ma20"] = g.idx.rolling(20).mean(); g["ma60"] = g.idx.rolling(60).mean()
    g["hi250"] = g.idx.shift(1).rolling(250).max()
    g["dd250"] = g.idx / g.hi250 - 1
    return g

def merge_agg(dst, src):
    for k, v in src.items():
        a = dst.setdefault(k, [0.0, 0, 0.0, 0, 0.0, 0])
        for i in range(6):
            a[i] += v[i]
    return dst

def market_state(last):
    if last.dd250 < -0.20:
        return "熊末深跌"
    if last.idx > last.ma60 and last.dd250 > -0.10 and last.breadth60 > 0.5:
        return "强势"
    return "震荡"

# ---------------- platform balanced (expand_scan + score caliber) ----------------

def platform_candidates(df, sym):
    """All (t0,t1) candidates, win=60, identical feature math to expand_scan.scan.
    No future-hold truncation: t1 up to last bar (daily use)."""
    o, h, l, c, v = (df[k].values for k in ["open", "high", "low", "close", "volume"])
    dates = df["date"].values; n = len(df)
    prev_c = np.roll(c, 1); prev_c[0] = c[0]
    tr = np.maximum(h - l, np.maximum(np.abs(h - prev_c), np.abs(l - prev_c))) / prev_c
    vol3 = pd.Series(v).rolling(3).mean().values
    tr5 = pd.Series(tr).rolling(5).mean().values
    tr20 = pd.Series(tr).rolling(20).mean().values
    ma60 = pd.Series(c).rolling(60).mean().values
    rets = np.zeros(n); rets[1:] = c[1:] / c[:-1] - 1
    nlim20 = pd.Series((rets > 0.095).astype(float)).rolling(20).sum().values
    P = pd.Series(h).shift(1).rolling(60).max().values
    anchor = np.zeros(n, bool)
    anchor[1:] = (c[1:] > P[1:]) & (c[:-1] <= P[:-1])  # first close breakout
    rows = []
    for t0 in np.where(anchor)[0]:
        if t0 < 85 or dates[t0] < np.datetime64("2009-01-01"):
            continue
        vol_base = v[t0-20:t0].mean(); tr_base = tr[t0-20:t0].mean()
        if vol_base <= 0 or tr_base <= 0:
            continue
        box60 = h[t0-60:t0].max() / l[t0-60:t0].min() - 1
        ret60_pre = c[t0] / c[t0-60] - 1
        for t1 in range(t0 + 1, min(t0 + 21, n)):
            E = c[t1]
            if E >= c[t0]:
                continue
            width = (E - P[t0]) / E
            if not (0.02 <= width < 0.08):
                continue
            rows.append(dict(sym=sym, win=60, t0=int(t0), t1=int(t1),
                            date=pd.Timestamp(dates[t1]), t0_date=pd.Timestamp(dates[t0]),
                            width=width, vol3=vol3[t1] / vol_base,
                            tr5_pre=tr5[t1] / tr_base,
                            atr5_20=tr5[t1] / tr20[t1] if tr20[t1] > 0 else np.nan,
                            box60=box60, ret60_pre=ret60_pre, nlim20=nlim20[t0],
                            dist_ma60=E / ma60[t1] - 1 if ma60[t1] > 0 else np.nan,
                            P=P[t0], E=E, close_t0=c[t0]))
    return rows

def dedup_df(sub):
    """expand_eval.dedup_df verbatim: first confirmation + spacing rule."""
    sub = sub.sort_values(["sym", "t1"])
    keep, last = [], {}
    syms, t0s, t1s = sub.sym.values, sub.t0.values, sub.t1.values
    for i in range(len(sub)):
        if t0s[i] <= last.get(syms[i], -10**9) + 20:
            continue
        keep.append(i); last[syms[i]] = t1s[i]
    s = sub.iloc[keep]
    return s.sort_values("t1").drop_duplicates(["sym", "t0"])

def platform_balanced(cand):
    if not len(cand):
        return cand
    m = ((cand.win == 60) & (cand.box60 <= .5) & (cand.ret60_pre <= .3) &
         (cand.nlim20 < 2) & (cand.width >= .03) & (cand.width < .06) &
         (cand.vol3 <= .95) & (cand.tr5_pre <= .70) & (cand.atr5_20 <= .85))
    return dedup_df(cand[m].copy())

def platform_forming(df, sym, confirmed_t0):
    """Heuristic (confirmation rate unmeasured): first-break anchors in last
    20 bars passing pre-structure, not yet confirmed, still above pivot.
    One row per stock (closest to confirmation)."""
    o, h, l, c, v = (df[k].values for k in ["open", "high", "low", "close", "volume"])
    dates = df["date"].values; n = len(df)
    if n < 200:
        return None
    prev_c = np.roll(c, 1); prev_c[0] = c[0]
    tr = np.maximum(h - l, np.maximum(np.abs(h - prev_c), np.abs(l - prev_c))) / prev_c
    P = pd.Series(h).shift(1).rolling(60).max().values
    rets = np.zeros(n); rets[1:] = c[1:] / c[:-1] - 1
    nlim20 = pd.Series((rets > 0.095).astype(float)).rolling(20).sum().values
    best = None
    for t0 in range(max(85, n - 20), n):
        if t0 in confirmed_t0:
            continue
        if not (c[t0] > P[t0] and c[t0-1] <= P[t0-1]):
            continue
        box60 = h[t0-60:t0].max() / l[t0-60:t0].min() - 1
        ret60_pre = c[t0] / c[t0-60] - 1
        if box60 > .5 or ret60_pre > .3 or nlim20[t0] >= 2:
            continue
        if c[-1] <= P[t0]:  # invalidated: back below pivot
            continue
        width_now = (c[-1] - P[t0]) / c[-1]
        if not (0 <= width_now < 0.08):
            continue
        vol_base = v[t0-20:t0].mean(); tr_base = tr[t0-20:t0].mean()
        vol_r = v[-3:].mean() / vol_base if vol_base > 0 else np.nan
        tr_r = tr[-5:].mean() / tr_base if tr_base > 0 else np.nan
        atr_r = tr[-5:].mean() / tr[-20:].mean()
        miss = []
        if not (.03 <= width_now < .06):
            miss.append(f"确认价须落{P[t0]/0.97:.2f}–{P[t0]/0.94:.2f}（现价{c[-1]:.2f}）")
        if c[-1] >= c[t0]:
            miss.append(f"须回踩至突破日收盘{c[t0]:.2f}下方")
        if vol_r > .95:
            miss.append(f"量比{vol_r:.2f}须≤0.95")
        if tr_r > .70:
            miss.append(f"TR{tr_r:.2f}须≤0.70")
        if atr_r > .85:
            miss.append(f"ATR{atr_r:.2f}须≤0.85")
        row = dict(sym=sym, t0=int(t0), t0_date=str(pd.Timestamp(dates[t0]).date()),
                   P=float(P[t0]), close_t0=float(c[t0]), close=float(c[-1]),
                   width_now=float(width_now), vol3=float(vol_r), tr5_pre=float(tr_r),
                   atr5_20=float(atr_r), box60=float(box60), ret60_pre=float(ret60_pre),
                   n_miss=len(miss), missing="；".join(miss) if miss else "条件已齐（待确认日判定）",
                   days_left=int(t0 + 20 - (n - 1)))
        if best is None or (row["n_miss"], abs(width_now - .045)) < (best["n_miss"], abs(best["width_now"] - .045)):
            best = row
    return best

# ---------------- trough final (trough.py + trough2 caliber) ----------------

def trough_scan(df, sym, midx):
    """Returns (final_signals, forming_or_None). Dedup in main pool BEFORE
    final filter, exactly as backtest. midx: Series date->index level."""
    o, h, l, c, v = (df[k].values for k in ["open", "high", "low", "close", "volume"])
    dates = df["date"].values; n = len(df)
    if n < 130:
        return [], None
    ma20 = pd.Series(c).rolling(20).mean().values
    ma60 = pd.Series(c).rolling(60).mean().values
    hi60 = pd.Series(h).shift(1).rolling(60).max().values
    vol20 = pd.Series(v).shift(1).rolling(20).mean().values
    below15 = pd.Series((c < ma20).astype(float)).shift(1).rolling(15).sum().values
    midx_arr = np.array([midx.get(pd.Timestamp(d), np.nan) for d in dates])
    rs = c / midx_arr
    rs_hi60 = pd.Series(rs).shift(1).rolling(60).max().values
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
            continue  # backtest skip; does not consume dedup slot
        last = T
        if not main:
            continue
        below = np.where(c[:T+1] >= ma60[:T+1])[0]
        days_below = T - below[-1] if len(below) else T
        rs_dd = rs[T] / rs_hi60[T] - 1 if np.isfinite(rs_hi60[T]) else np.nan
        if days_below >= 60 and rs_dd > -0.15 and volr < 2:
            sigs.append(dict(sym=sym, date=pd.Timestamp(dates[T]), T=int(T),
                             close=float(c[T]), stop=float(stop), dd=float(dd),
                             volr=float(volr), rs_dd60=float(rs_dd),
                             days_below60=int(days_below),
                             dist_ma60=float(c[T] / ma60[T] - 1),
                             pending_buy=bool(T == n - 1)))
    # forming: heuristic, one row, exclude if confirmed within last 20 bars
    forming = None
    T = n - 1
    if T >= 130 and not any(s["T"] > T - 20 for s in sigs):
        dd = c[T] / hi60[T] - 1 if np.isfinite(hi60[T]) else np.nan
        rs_dd = rs[T] / rs_hi60[T] - 1 if np.isfinite(rs_hi60[T]) else np.nan
        below = np.where(c[:T+1] >= ma60[:T+1])[0]
        days_below = T - below[-1] if len(below) else T
        if (dd <= -0.25 and days_below >= 60 and rs_dd > -0.15
                and c[T] <= ma20[T] and c[T] / ma20[T] - 1 > -0.05):
            forming = dict(sym=sym, close=float(c[T]), gap_ma20=float(c[T] / ma20[T] - 1),
                           stop=float(l[T-19:T+1].min()), dd=float(dd),
                           rs_dd60=float(rs_dd), days_below60=int(days_below),
                           volr=float(v[T] / vol20[T]))
    return sigs, forming

# ---------------- VCP strict (vcp.py caliber) ----------------

def _zigzag(h, l, rev):
    piv = []
    ext_i, ext_p, ext_k = 0, h[0], 1
    for i in range(1, len(h)):
        if ext_k == 1:
            if h[i] > ext_p:
                ext_i, ext_p = i, h[i]
            elif l[i] < ext_p * (1 - rev):
                piv.append((ext_i, ext_p, 1)); ext_i, ext_p, ext_k = i, l[i], -1
        else:
            if l[i] < ext_p:
                ext_i, ext_p = i, l[i]
            elif h[i] > ext_p * (1 + rev):
                piv.append((ext_i, ext_p, -1)); ext_i, ext_p, ext_k = i, h[i], 1
    piv.append((ext_i, ext_p, ext_k))
    return piv

def _contractions(piv):
    legs = []
    for i in range(len(piv) - 1):
        if piv[i][2] == 1 and piv[i+1][2] == -1:
            hi_i, hi_p = piv[i][0], piv[i][1]
            lo_i, lo_p = piv[i+1][0], piv[i+1][1]
            legs.append((hi_i, hi_p, lo_i, lo_p, 1 - lo_p / hi_p))
    return legs

VCP_CFG = dict(rev=0.04, tol=0.0, last_max=0.08, vol_ratio=0.75, brk_vol=1.4,
               min_legs=2, hi_tol=0.02, lo_tol=0.01, first_min=0.08,
               base_min=35, base_max=200)

def vcp_scan(df, sym):
    """Strict group only; 40d dedup from history start; t up to last bar."""
    o, h, l, c, v = (df[k].values for k in ["open", "high", "low", "close", "volume"])
    dates = df["date"].values; n = len(df)
    if n < 261:
        return []
    s = pd.Series(c)
    ma50 = s.rolling(50).mean().values; ma150 = s.rolling(150).mean().values
    ma200 = s.rolling(200).mean().values; ma60 = s.rolling(60).mean().values
    hi250 = pd.Series(h).rolling(250).max().values
    lo250 = pd.Series(l).rolling(250).min().values
    hi15prior = pd.Series(h).shift(1).rolling(15).max().values
    vol50 = pd.Series(v).shift(1).rolling(50).mean().values
    cfg = VCP_CFG; out = []; last_trig = -10**9
    for t in range(260, n):
        if dates[t] < np.datetime64("2009-01-01"):
            continue
        if not (c[t] > ma50[t] > ma150[t] > ma200[t]):
            continue
        if not (ma150[t] > ma150[t-20] and ma200[t] > ma200[t-20]):
            continue
        if c[t] < 0.75 * hi250[t] or c[t] < 1.30 * lo250[t]:
            continue
        if not c[t] > hi15prior[t]:
            continue
        if t - last_trig < 40:
            continue
        if v[t] < cfg["brk_vol"] * vol50[t]:
            continue
        a = max(0, t - 340)
        piv = [(i + a, p, k) for i, p, k in _zigzag(h[a:t], l[a:t], cfg["rev"])]
        legs = _contractions(piv)
        if len(legs) < cfg["min_legs"]:
            continue
        chosen = None
        for k in (4, 3, 2):
            if len(legs) < k:
                continue
            cand = legs[-k:]; depths = [x[4] for x in cand]
            if any(d < 0.025 or d > 0.35 for d in depths):
                continue
            if depths[-1] > cfg["last_max"] or depths[0] < cfg["first_min"]:
                continue
            if any(depths[i+1] > depths[i] * (1 + cfg["tol"]) for i in range(k-1)):
                continue
            if any(cand[i+1][1] > cand[i][1] * (1 + cfg["hi_tol"]) for i in range(k-1)):
                continue
            if any(cand[i+1][3] < cand[i][3] * (1 - cfg["lo_tol"]) for i in range(k-1)):
                continue
            base_days = t - cand[0][0]
            if not (cfg["base_min"] <= base_days <= cfg["base_max"]):
                continue
            if cand[0][1] < 0.88 * h[cand[0][0]:t].max():
                continue
            vf = v[cand[0][0]:cand[0][2]+1].mean()
            vl = v[cand[-1][0]:cand[-1][2]+1].mean()
            if vl > cfg["vol_ratio"] * vf:
                continue
            pivot = cand[-1][1]
            if not (c[t] > pivot and c[t-1] <= pivot * 1.02):
                continue
            if t - cand[-1][0] > 60:
                continue
            chosen = (cand, pivot, base_days); break
        if not chosen:
            continue
        cand, pivot, base_days = chosen
        last_trig = t
        out.append(dict(sym=sym, date=pd.Timestamp(dates[t]), t=int(t),
                        close=float(c[t]), pivot=float(pivot),
                        stop=float(cand[-1][3]), stop_fixed=float(c[t] * 0.925),
                        nlegs=len(cand), base_days=int(base_days),
                        depths="/".join(f"{x[4]:.0%}" for x in cand),
                        dist_ma60=float(c[t] / ma60[t] - 1),
                        pending_buy=bool(t == n - 1)))
    return out
