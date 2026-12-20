#!/usr/bin/env python3
"""形成中名单转化率与提前埋伏价值：历史逐日回放。

形成中定义（事前声明，与 daily 扫描启发式一致，VCP 为本次新定义）：
- 平台：锚点 t0 首次突破60日高、事前结构过关（box60<=50%, ret60<=30%,
  涨停<2），且当日 d in [t0, t0+19]、尚未均衡档确认、收盘仍在 pivot 上方、
  width_now=(c-P)/c in [0,8%)。锚点级 episode，首次进入状态日为起点。
  结局窗口至 t0+20：均衡档候选确认 / 收盘跌破 pivot 失效 / 到期未确认。
- trough：dd60<=-25%、MA60下>=60日、RS距60日高>-15%、收盘<=MA20且距MA20>-5%、
  近20日无已确认信号。episode=首次进入状态日（与上一 episode 间隔>20日）。
  结局窗口20日：最终信号确认 / 收盘跌破形成中失效位(前20日低) / 到期。
- VCP（新定义）：趋势模板过关、收缩结构满足严格档全部结构条件（同 vcp_scan
  chosen 逻辑，去掉突破与突破量条件）、收盘在 pivot 下方5%以内（含等于）。
  episode=首次进入状态日（间隔>40日）。结局窗口40日（另报20日）：
  严格档信号确认 / 收盘跌破末段收缩低点 / 到期。

提前埋伏：episode 起点次日开盘买，止损=形成中失效位（平台 pivot /
trough 前20日低 / VCP 末段收缩低点）；确认后买：确认日次日开盘，止损同型
（平台 pivot / trough 信号止损 / VCP 末段收缩低点）。
退出统一：protect=max(止损, 0.85*持仓期最高收盘)，低点触及退出，
买入后60个交易日内到期收盘退出，T+1，往返摩擦0.30%按宽度换算R扣减。
无未来函数：状态判定只用当日及之前数据；结局/收益为事后统计。
"""
import os, sys, glob, json
import numpy as np, pandas as pd
from multiprocessing import Pool
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "daily"))
import signals as S

BASE = os.path.dirname(os.path.abspath(__file__))
FEE = 0.0030
MIDX = None

def init(midx):
    global MIDX
    MIDX = midx

def trade(df, event_i, stop):
    """次日开盘买入模拟。返回 dict 或 None（不可成交）。"""
    o, h, l, c = df.open.values, df.high.values, df.low.values, df.close.values
    e = event_i + 1
    if e >= len(df):
        return None
    entry = float(o[e])
    if entry <= stop or stop <= 0:
        return None
    width = (entry - stop) / entry
    end = min(e + 59, len(df) - 1)
    maxc = entry
    exit_i, exit_p = end, float(c[end])
    touch10 = touch_stop = None
    for i in range(e, end + 1):
        if touch10 is None and touch_stop is None:
            if l[i] <= stop:
                touch_stop = i
            elif h[i] >= entry * 1.10:
                touch10 = i
        if i > e:
            protect = max(stop, 0.85 * maxc)
            if l[i] <= protect:
                exit_i = i
                exit_p = float(o[i]) if o[i] < protect else float(protect)
                break
            maxc = max(maxc, float(c[i]))
    r = (exit_p - entry) / (entry - stop) - FEE / width
    return dict(entry=entry, width=width, r=r, hold=int(exit_i - e),
                mfe=float(h[e:end+1].max() / entry - 1),
                touch10_first=bool(touch10 is not None))

def platform_episodes(df, sym):
    cand = S.platform_candidates(df, sym)
    cand_df = pd.DataFrame(cand)
    # 均衡档候选（未去重）与最终信号（去重后）
    conf_cand = {}
    final_t0 = set()
    if len(cand_df):
        m = ((cand_df.box60 <= .5) & (cand_df.ret60_pre <= .3) &
             (cand_df.nlim20 < 2) & (cand_df.width >= .03) & (cand_df.width < .06) &
             (cand_df.vol3 <= .95) & (cand_df.tr5_pre <= .70) & (cand_df.atr5_20 <= .85))
        sub = cand_df[m]
        for t0, g in sub.groupby("t0"):
            conf_cand[int(t0)] = int(g.t1.min())
        fin = S.platform_balanced(cand_df)
        if len(fin):
            final_t0 = set(fin.t0.astype(int))
    o, h, l, c, v = (df[k].values for k in ["open", "high", "low", "close", "volume"])
    dates = df.date.values; n = len(df)
    P = pd.Series(h).shift(1).rolling(60).max().values
    prev_c = np.roll(c, 1); prev_c[0] = c[0]
    tr_arr = np.maximum(h - l, np.maximum(np.abs(h - prev_c), np.abs(l - prev_c))) / prev_c
    rets = np.zeros(n); rets[1:] = c[1:] / c[:-1] - 1
    nlim20 = pd.Series((rets > 0.095).astype(float)).rolling(20).sum().values
    anchor = np.zeros(n, bool)
    anchor[1:] = (c[1:] > P[1:]) & (c[:-1] <= P[:-1])
    eps = []
    for t0 in np.where(anchor)[0]:
        if t0 < 85 or dates[t0] < np.datetime64("2009-01-01"):
            continue
        box60 = h[t0-60:t0].max() / l[t0-60:t0].min() - 1
        ret60 = c[t0] / c[t0-60] - 1
        if box60 > .5 or ret60 > .3 or nlim20[t0] >= 2:
            continue
        t1 = conf_cand.get(int(t0))
        # 首次进入形成中状态日（跌破pivot/跑远的日子跳过，可再进入）
        start = None
        for d in range(t0, min(t0 + 20, n)):
            if t1 is not None and d >= t1:
                break
            if c[d] <= P[t0]:
                continue
            w = (c[d] - P[t0]) / c[d]
            if 0 <= w < 0.08:
                start = d; break
        if start is None:
            continue
        end_win = t1 if t1 is not None else min(t0 + 20, n - 1)
        invalidated = bool((c[start+1:end_win+1] <= P[t0]).any()) if end_win > start else False
        if t1 is not None:
            outcome, wait = "confirmed", int(t1 - start)
        elif invalidated:
            outcome, wait = "invalidated", None
        else:
            outcome, wait = "expired", None
        # 起点日缺条件数（与 daily forming missing 口径一致）
        vol_base = v[t0-20:t0].mean(); tr_base = tr_arr[t0-20:t0].mean()
        w_now = (c[start] - P[t0]) / c[start]
        n_miss = int(not (.03 <= w_now < .06)) + int(c[start] >= c[t0]) \
            + int(v[start-2:start+1].mean() / vol_base > .95 if vol_base > 0 else 1) \
            + int(tr_arr[start-4:start+1].mean() / tr_base > .70 if tr_base > 0 else 1) \
            + int(tr_arr[start-4:start+1].mean() / tr_arr[start-19:start+1].mean() > .85)
        ep = dict(sym=sym, form="platform", start_date=pd.Timestamp(dates[start]),
                  t0=int(t0), start=int(start), outcome=outcome, wait=wait,
                  final_signal=bool(int(t0) in final_t0 and outcome == "confirmed"),
                  invalidated=invalidated, n_miss=n_miss, stop=float(P[t0]))
        tr = trade(df, start, float(P[t0]))
        if tr: ep.update({f"early_{k}": v for k, v in tr.items()})
        if outcome == "confirmed" and t1 is not None:
            tr2 = trade(df, t1, float(P[t0]))
            if tr2: ep.update({f"conf_{k}": v for k, v in tr2.items()})
        eps.append(ep)
    return eps

def trough_episodes(df, sym):
    sigs, _ = S.trough_scan(df, sym, MIDX)
    sig_T = sorted(s["T"] for s in sigs)
    sig_by_T = {s["T"]: s for s in sigs}
    o, h, l, c, v = (df[k].values for k in ["open", "high", "low", "close", "volume"])
    dates = df.date.values; n = len(df)
    if n < 200:
        return [], sigs
    ma20 = pd.Series(c).rolling(20).mean().values
    ma60 = pd.Series(c).rolling(60).mean().values
    hi60 = pd.Series(h).shift(1).rolling(60).max().values
    midx_arr = np.array([MIDX.get(pd.Timestamp(d), np.nan) for d in dates])
    rs = c / midx_arr
    rs_hi60 = pd.Series(rs).shift(1).rolling(60).max().values
    # days_below_ma60 向量化
    above = (c >= ma60)
    days_below = np.zeros(n, int)
    last_above = -1
    for i in range(n):
        if above[i] or not np.isfinite(ma60[i]):
            last_above = i
        days_below[i] = i - last_above
    eps = []
    last_start = -10**9
    sig_arr = np.array(sig_T) if sig_T else np.array([], int)
    for d in range(130, n):
        if dates[d] < np.datetime64("2009-01-01"):
            continue
        if d - last_start <= 20:
            continue
        if not np.isfinite(hi60[d]) or not np.isfinite(ma20[d]):
            continue
        dd = c[d] / hi60[d] - 1
        rs_dd = rs[d] / rs_hi60[d] - 1 if np.isfinite(rs_hi60[d]) else np.nan
        if not (dd <= -0.25 and days_below[d] >= 60 and rs_dd > -0.15
                and c[d] <= ma20[d] and c[d] / ma20[d] - 1 > -0.05):
            continue
        if len(sig_arr) and ((sig_arr > d - 20) & (sig_arr <= d)).any():
            continue
        last_start = d
        stop = float(l[d-19:d+1].min())
        outcome, wait, conf_T, invalidated = "expired", None, None, False
        for i in range(d + 1, min(d + 21, n)):
            if c[i] < stop:
                invalidated = True
            if i in sig_by_T:
                outcome, wait, conf_T = "confirmed", int(i - d), i; break
        if outcome != "confirmed" and invalidated:
            outcome = "invalidated"
        ep = dict(sym=sym, form="trough", start_date=pd.Timestamp(dates[d]),
                  start=int(d), outcome=outcome, wait=wait, stop=stop,
                  invalidated=invalidated,
                  final_signal=bool(outcome == "confirmed"))
        tr = trade(df, d, stop)
        if tr: ep.update({f"early_{k}": v for k, v in tr.items()})
        if conf_T is not None:
            tr2 = trade(df, conf_T, float(sig_by_T[conf_T]["stop"]))
            if tr2: ep.update({f"conf_{k}": v for k, v in tr2.items()})
        eps.append(ep)
    return eps, sigs

def vcp_structure(h, l, v, t):
    """严格档结构条件（去突破/突破量），返回 (pivot, stop) 或 None。"""
    cfg = S.VCP_CFG
    a = max(0, t - 340)
    piv = [(i + a, p, k) for i, p, k in S._zigzag(h[a:t], l[a:t], cfg["rev"])]
    legs = S._contractions(piv)
    if len(legs) < cfg["min_legs"]:
        return None
    for k in (4, 3, 2):
        if len(legs) < k:
            continue
        cand = legs[-k:]; depths = [x[4] for x in cand]
        if any(dd < 0.025 or dd > 0.35 for dd in depths):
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
        if t - cand[-1][0] > 60:
            continue
        return float(cand[-1][1]), float(cand[-1][3])
    return None

def vcp_episodes(df, sym):
    sigs = S.vcp_scan(df, sym)
    sig_by_t = {s["t"]: s for s in sigs}
    o, h, l, c, v = (df[k].values for k in ["open", "high", "low", "close", "volume"])
    dates = df.date.values; n = len(df)
    if n < 300:
        return [], sigs
    s = pd.Series(c)
    ma50 = s.rolling(50).mean().values; ma150 = s.rolling(150).mean().values
    ma200 = s.rolling(200).mean().values
    hi250 = pd.Series(h).rolling(250).max().values
    lo250 = pd.Series(l).rolling(250).min().values
    hi15prior = pd.Series(h).shift(1).rolling(15).max().values
    eps = []
    last_start = -10**9
    for t in range(260, n):
        if dates[t] < np.datetime64("2009-01-01") or t - last_start <= 40:
            continue
        if t in sig_by_t:
            continue
        if not (c[t] > ma50[t] > ma150[t] > ma200[t]):
            continue
        if not (ma150[t] > ma150[t-20] and ma200[t] > ma200[t-20]):
            continue
        if c[t] < 0.75 * hi250[t] or c[t] < 1.30 * lo250[t]:
            continue
        # 预过滤：价格须接近近期高点（pivot 在其上方5%内才可能）
        if c[t] < 0.93 * hi15prior[t]:
            continue
        st = vcp_structure(h, l, v, t)
        if st is None:
            continue
        pivot, stop = st
        if not (0.95 * pivot <= c[t] <= pivot):
            continue
        last_start = t
        outcome, wait, conf_t, wait20, invalidated = "expired", None, None, False, False
        for i in range(t + 1, min(t + 41, n)):
            if c[i] < stop:
                invalidated = True
            if i in sig_by_t:
                outcome, wait, conf_t = "confirmed", int(i - t), i
                wait20 = wait <= 20
                break
        if outcome != "confirmed" and invalidated:
            outcome = "invalidated"
        ep = dict(sym=sym, form="vcp", start_date=pd.Timestamp(dates[t]),
                  start=int(t), outcome=outcome, wait=wait, stop=stop,
                  pivot=pivot, conf20=bool(wait20), invalidated=invalidated,
                  final_signal=bool(outcome == "confirmed"))
        tr = trade(df, t, stop)
        if tr: ep.update({f"early_{k}": v for k, v in tr.items()})
        if conf_t is not None:
            tr2 = trade(df, conf_t, float(sig_by_t[conf_t]["stop"]))
            if tr2: ep.update({f"conf_{k}": v for k, v in tr2.items()})
        eps.append(ep)
    return eps, sigs

def work(path):
    sym = os.path.basename(path)[:-4]
    raw, fac = S.load_raw(path)
    if raw is None:
        return [], [], []
    df = S.qfq_df(raw, fac, 200)
    if df is None:
        return [], [], []
    pe = platform_episodes(df, sym)
    te, tsigs = trough_episodes(df, sym)
    ve, vsigs = [], []
    df300 = S.qfq_df(raw, fac, 300)
    if df300 is not None:
        ve, vsigs = vcp_episodes(df300, sym)
    # 确认信号覆盖：信号前20日（VCP 40日）内有无 forming episode
    cov = []
    for form, eps, sigs, win in [("trough", te, tsigs, 20), ("vcp", ve, vsigs, 40)]:
        starts = sorted(e["start"] for e in eps)
        for s in sigs:
            t = s.get("T", s.get("t"))
            cov.append(dict(sym=sym, form=form, sig_date=s["date"],
                            covered=bool(any(t - win <= st < t for st in starts))))
    return pe + te + ve, cov, []

def main():
    mkt = pd.read_csv(os.path.join(BASE, "daily/2026-12-18/market.csv"),
                      parse_dates=["date"])
    midx = {pd.Timestamp(r.date): r.idx for r in mkt.itertuples()}
    paths = sorted(glob.glob(os.path.join(BASE, "data", "*.pkl")))
    paths = [p for p in paths if not p.endswith("_list.pkl")]
    print("stocks", len(paths), flush=True)
    all_eps, all_cov = [], []
    with Pool(3, initializer=init, initargs=(midx,)) as pool:
        for i, (eps, cov, _) in enumerate(pool.imap_unordered(work, paths, chunksize=20)):
            all_eps += eps; all_cov += cov
            if i % 500 == 0:
                print(i, len(all_eps), flush=True)
    ep = pd.DataFrame(all_eps)
    ep.to_csv(os.path.join(BASE, "forming_episodes.csv"), index=False)
    pd.DataFrame(all_cov).to_csv(os.path.join(BASE, "forming_coverage.csv"), index=False)
    print(ep.groupby(["form", "outcome"]).size())

if __name__ == "__main__":
    main()
