#!/usr/bin/env python3
"""Exp 2: Realistic A-Share Execution Friction, Liquidity Floor, and True Daily MTM Portfolio Sim.

Reads actual daily QFQ OHLCV bars from local kdata + qfq cache for all 9,790 stand-follow signals,
caches 65-day forward OHLCV arrays (reused by Exp 3 for right-tail extension), and evaluates:
  - Tier 0: Original baseline (intraday -8% exact, close exits at close[d], 0.30% RT fee)
  - Tier 1: Gap-through price stop + limit-down blocking (close exits at close[d] unless sealed at LD) + 0.30%
  - Tier 2: Gap-through price stop + limit-down blocking + close exits executed at open[d+1] + 0.30%
  - Tier 3: Tier 1 + extra 0.30% slippage (0.60% RT)
  - Tier 4: Tier 2 + extra 0.30% slippage (0.60% RT)  [critique's exact stress test]
  - Tier 5: Tier 2 + amt20-tiered impact cost (0.4% to 1.0% RT)
Also evaluates:
  - amt20 liquidity buckets & >=50M / >=100M floors
  - True daily Mark-to-Market (MTM) portfolio equity curve, MaxDD, Sharpe, Calmar (vs realized-only)
  - Extra execution audit on 三形态 (close-at-limit-down & gap slippage check on 1,004 executable trades)
"""
from __future__ import annotations

import os
import sys
from multiprocessing import Pool
from pathlib import Path
import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
PSF = REPO / "platform_stand_follow_20261225"
RV2 = REPO / "research-v2"
OUT = Path(__file__).resolve().parent

sys.path.insert(0, str(PSF))
import local_data as LD  # noqa: E402

MAX_FWD = 65  # store 65 trading days from entry_date (day 0 = entry_date)


def limit_pct_arr(sym: str, dates: np.ndarray) -> np.ndarray:
    code = sym[2:]
    n = len(dates)
    if code.startswith(("688", "689")):
        return np.full(n, 0.20)
    if code.startswith(("300", "301")):
        cut = np.datetime64("2020-08-24")
        return np.where(dates >= cut, 0.20, 0.10)
    if sym.startswith("bj") or code.startswith(("8", "4", "920")):
        return np.full(n, 0.30)
    return np.full(n, 0.10)


_BY = None


def _init_worker(by):
    global _BY
    _BY = by


def _extract_symbol(sym: str):
    df = LD.load_qfq_df(sym, min_bars=200)
    if df is None:
        return []
    dates = pd.to_datetime(df["date"]).dt.normalize().values
    o = df["open"].values.astype(float)
    h = df["high"].values.astype(float)
    l = df["low"].values.astype(float)
    c = df["close"].values.astype(float)
    n = len(df)
    # Precompute MA10, MA20 on close
    s_c = pd.Series(c)
    ma10 = s_c.rolling(10).mean().values
    ma20 = s_c.rolling(20).mean().values
    lim = limit_pct_arr(sym, dates)
    pc = np.empty(n)
    pc[0] = o[0]
    pc[1:] = c[:-1]

    # One-word limit-down: open==high==low and open/prev_close - 1 <= -(lim - 0.008) (or ST ~ -5%)
    oneword = (np.abs(o - h) <= 1e-6 * np.maximum(o, 1e-9)) & (np.abs(o - l) <= 1e-6 * np.maximum(o, 1e-9))
    chg_o = o / np.maximum(pc, 1e-9) - 1.0
    chg_c = c / np.maximum(pc, 1e-9) - 1.0
    ow_ld = oneword & ((chg_o <= -(lim - 0.008)) | ((lim == 0.10) & (chg_o >= -0.056) & (chg_o <= -0.044)))
    ow_lu = oneword & ((chg_o >= (lim - 0.008)) | ((lim == 0.10) & (chg_o >= 0.044) & (chg_o <= 0.056)))
    # Sealed at limit-down at close: close == low and chg_c <= -(lim - 0.006) (or ST ~ -5% and close==low)
    close_ld = (np.abs(c - l) <= 1e-6 * np.maximum(c, 1e-9)) & (
        (chg_c <= -(lim - 0.006)) | ((lim == 0.10) & (chg_c >= -0.055) & (chg_c <= -0.046) & oneword)
    )

    date_to_idx = {d: i for i, d in enumerate(dates)}
    out = []
    for row_idx, ed in _BY[sym]:
        e = date_to_idx.get(ed)
        if e is None or o[e] <= 0:
            continue
        k = min(MAX_FWD, n - e)
        O_rel = np.full(MAX_FWD, np.nan)
        H_rel = np.full(MAX_FWD, np.nan)
        L_rel = np.full(MAX_FWD, np.nan)
        C_rel = np.full(MAX_FWD, np.nan)
        M10_rel = np.full(MAX_FWD, np.nan)
        M20_rel = np.full(MAX_FWD, np.nan)
        OW_LD = np.zeros(MAX_FWD, dtype=bool)
        CL_LD = np.zeros(MAX_FWD, dtype=bool)
        DT_INT = np.zeros(MAX_FWD, dtype=np.int64)

        p0 = o[e]
        O_rel[:k] = o[e:e + k] / p0 - 1.0
        H_rel[:k] = h[e:e + k] / p0 - 1.0
        L_rel[:k] = l[e:e + k] / p0 - 1.0
        C_rel[:k] = c[e:e + k] / p0 - 1.0
        M10_rel[:k] = ma10[e:e + k] / p0 - 1.0
        M20_rel[:k] = ma20[e:e + k] / p0 - 1.0
        OW_LD[:k] = ow_ld[e:e + k]
        CL_LD[:k] = close_ld[e:e + k]
        DT_INT[:k] = dates[e:e + k].astype("datetime64[D]").astype(np.int64)

        out.append((row_idx, k, bool(ow_lu[e]), O_rel, H_rel, L_rel, C_rel, M10_rel, M20_rel, OW_LD, CL_LD, DT_INT))
    return out


def build_or_load_paths(j: pd.DataFrame) -> dict:
    cache_fp = OUT / "sf_65d_paths_cache.npz"
    if cache_fp.is_file():
        z = np.load(cache_fp)
        if len(z["valid_len"]) == len(j):
            return {k: z[k] for k in z.files}

    by = {}
    ed_arr = pd.to_datetime(j["entry_date"]).dt.normalize().values
    for idx, (sym, ed) in enumerate(zip(j["sym"].values, ed_arr)):
        by.setdefault(sym, []).append((idx, ed))

    n = len(j)
    valid_len = np.zeros(n, dtype=np.int32)
    entry_ow_lu = np.zeros(n, dtype=bool)
    O = np.full((n, MAX_FWD), np.nan, dtype=np.float32)
    H = np.full((n, MAX_FWD), np.nan, dtype=np.float32)
    L = np.full((n, MAX_FWD), np.nan, dtype=np.float32)
    C = np.full((n, MAX_FWD), np.nan, dtype=np.float32)
    M10 = np.full((n, MAX_FWD), np.nan, dtype=np.float32)
    M20 = np.full((n, MAX_FWD), np.nan, dtype=np.float32)
    OW_LD = np.zeros((n, MAX_FWD), dtype=bool)
    CL_LD = np.zeros((n, MAX_FWD), dtype=bool)
    DT_INT = np.zeros((n, MAX_FWD), dtype=np.int64)

    with Pool(8, initializer=_init_worker, initargs=(by,)) as pool:
        for res in pool.imap_unordered(_extract_symbol, list(by.keys()), chunksize=25):
            for (row_idx, k, is_lu, o_r, h_r, l_r, c_r, m10_r, m20_r, ow_l, cl_l, dt_i) in res:
                valid_len[row_idx] = k
                entry_ow_lu[row_idx] = is_lu
                O[row_idx] = o_r
                H[row_idx] = h_r
                L[row_idx] = l_r
                C[row_idx] = c_r
                M10[row_idx] = m10_r
                M20[row_idx] = m20_r
                OW_LD[row_idx] = ow_l
                CL_LD[row_idx] = cl_l
                DT_INT[row_idx] = dt_i

    data = dict(valid_len=valid_len, entry_ow_lu=entry_ow_lu, O=O, H=H, L=L, C=C,
                M10=M10, M20=M20, OW_LD=OW_LD, CL_LD=CL_LD, DT_INT=DT_INT)
    np.savez_compressed(cache_fp, **data)
    return data


def simulate_tier(paths: dict, pivot_ret: np.ndarray, Runit: np.ndarray, amt20: np.ndarray,
                  mode: str, fee_rt: float = 0.003, price_stop: float = 0.08):
    """Simulate 4-exit strategy under different execution realism modes.

    mode:
      - 'T0_baseline': intraday exact -8%, close exits at C[d], no LD check
      - 'T1_close_ld_gap': gap-through price stop (min(O[d], -8%)), LD deferral for both price & close exits
      - 'T2_nextopen_ld_gap': gap-through price stop, close exits executed at O[d+1] (deferred if LD)
      - 'T5_tiered_impact': same execution as T2, fee_rt varies by amt20
    """
    O, H, L, C = paths["O"], paths["H"], paths["L"], paths["C"]
    OW_LD, CL_LD, VLEN = paths["OW_LD"], paths["CL_LD"], paths["valid_len"]
    n = len(pivot_ret)

    gross = np.full(n, np.nan)
    exit_day = np.full(n, 19, dtype=np.int32)  # 0-indexed day of actual fill
    kind = np.array(["到期20日"] * n, dtype=object)
    ld_deferred_cnt = np.zeros(n, dtype=np.int32)
    gap_stop_cnt = np.zeros(n, dtype=bool)

    def defer_from_open(i: int, start_d: int) -> tuple[float, int, int]:
        """Try to sell at open[start_d]; if one-word LD, defer until first non-one-word-LD open."""
        vlen = int(VLEN[i])
        d = start_d
        defers = 0
        while d < vlen and OW_LD[i, d]:
            d += 1
            defers += 1
        if d >= vlen:
            d = vlen - 1
            return float(C[i, d]), d, defers
        return float(O[i, d]), d, defers

    for i in range(n):
        vlen = int(VLEN[i])
        if vlen < 20:
            continue
        mfe = float(H[i, 0])
        done = False
        for d in range(1, 20):
            if H[i, d] > mfe:
                mfe = float(H[i, d])
            # 1. Intraday price stop
            if L[i, d] <= -price_stop:
                if mode == "T0_baseline":
                    gross[i] = -price_stop
                    exit_day[i] = d
                    kind[i] = "价格止损"
                else:
                    if OW_LD[i, d]:
                        p_fill, d_fill, defs = defer_from_open(i, d + 1)
                        gross[i] = p_fill
                        exit_day[i] = d_fill
                        ld_deferred_cnt[i] = defs + 1
                    elif O[i, d] <= -price_stop:
                        gross[i] = float(O[i, d])
                        exit_day[i] = d
                        gap_stop_cnt[i] = True
                    else:
                        gross[i] = -price_stop
                        exit_day[i] = d
                    kind[i] = "价格止损"
                done = True
                break

            if d == 19:
                break

            # 2. Close-based triggers (priority: structure > logic > time)
            trig = None
            if C[i, d] <= pivot_ret[i]:
                trig = "结构止损"
            elif d <= 5 and C[i, d] < -0.02 and C[i, d - 1] < -0.02 and mfe < 0.03:
                trig = "逻辑止损"
            elif (d == 4 and C[i, d] <= 0.0 and mfe < 0.03) or (d == 9 and C[i, d] < 0.02 and mfe < 0.05):
                trig = "时间止损"

            if trig is not None:
                kind[i] = trig
                if mode == "T0_baseline":
                    gross[i] = float(C[i, d])
                    exit_day[i] = d
                elif mode == "T1_close_ld_gap":
                    if CL_LD[i, d] or OW_LD[i, d]:
                        p_fill, d_fill, defs = defer_from_open(i, d + 1)
                        gross[i] = p_fill
                        exit_day[i] = d_fill
                        ld_deferred_cnt[i] = defs + 1
                    else:
                        gross[i] = float(C[i, d])
                        exit_day[i] = d
                else:  # T2 / T5: strict next-day open execution
                    p_fill, d_fill, defs = defer_from_open(i, d + 1)
                    gross[i] = p_fill
                    exit_day[i] = d_fill
                    ld_deferred_cnt[i] = defs
                done = True
                break

        if not done:
            kind[i] = "到期20日"
            if mode == "T0_baseline":
                gross[i] = float(C[i, 19])
                exit_day[i] = 19
            elif mode == "T1_close_ld_gap":
                if CL_LD[i, 19] or OW_LD[i, 19]:
                    p_fill, d_fill, defs = defer_from_open(i, 20)
                    gross[i] = p_fill
                    exit_day[i] = d_fill
                    ld_deferred_cnt[i] = defs + 1
                else:
                    gross[i] = float(C[i, 19])
                    exit_day[i] = 19
            else:
                if vlen > 20:
                    p_fill, d_fill, defs = defer_from_open(i, 20)
                    gross[i] = p_fill
                    exit_day[i] = d_fill
                    ld_deferred_cnt[i] = defs
                else:
                    gross[i] = float(C[i, 19])
                    exit_day[i] = 19

    if mode == "T5_tiered_impact":
        fee = np.where(amt20 < 30e6, 0.010, np.where(amt20 < 50e6, 0.008, np.where(amt20 < 100e6, 0.006, 0.004)))
    else:
        fee = np.full(n, fee_rt)

    net = gross - fee
    R = net / Runit
    return dict(gross=gross, net=net, R=R, hold=exit_day + 1, exit_day=exit_day,
                kind=kind, ld_def=ld_deferred_cnt, gap_stop=gap_stop_cnt)


def sim_true_mtm_portfolio(j: pd.DataFrame, paths: dict, sim_res: dict, mkt_dates: np.ndarray,
                           mask: np.ndarray, risk_map: dict, maxpos=8, maxday=3, poscap=0.15,
                           grosscap=0.80, sort="amt", seed=1, min_amt=0.0):
    """Exact daily Mark-to-Market portfolio simulator (tracks unrealized intraday/close PnL daily)."""
    idx = np.where(mask & (j["amt20"].values >= min_amt) & np.isfinite(sim_res["net"]))[0]
    ed_int = pd.to_datetime(j["entry_date"]).dt.normalize().values.astype("datetime64[D]").astype(np.int64)
    if sort == "amt":
        idx = idx[np.lexsort((-j["amt20"].values[idx], ed_int[idx]))]
    else:
        r = np.random.default_rng(seed)
        idx = idx[np.lexsort((r.random(len(idx)), ed_int[idx]))]

    # Pre-group candidate indices by entry date int
    cand_by_day = {}
    for i in idx:
        cand_by_day.setdefault(int(ed_int[i]), []).append(int(i))

    cal = mkt_dates.astype("datetime64[D]").astype(np.int64)
    cal = cal[(cal >= int(ed_int[idx].min())) & (cal <= int(ed_int[idx].max()) + 30)]
    C_rel = paths["C"]
    DT_INT = paths["DT_INT"]
    VLEN = paths["valid_len"]
    env_arr = j["env"].values
    ew_arr = j["entry_width"].values
    net_arr = sim_res["net"]
    R_arr = sim_res["R"]
    exd_arr = sim_res["exit_day"]

    cash = 1.0
    # Active positions: list of dicts with trade idx, notional, entry_d_int, exit_d_int, day_map
    active = []
    nav_series = np.empty(len(cal))
    expo_series = np.empty(len(cal))
    taken_R = []
    taken_net = []

    for t_i, dt in enumerate(cal):
        dt = int(dt)
        # 1. Close positions exiting today or earlier (realize final net return)
        # Note: if exiting today, cash receives notional * (1 + net_arr[i])
        # Wait: positions exiting BEFORE today were already closed; check exit_dt == dt after opening?
        # No: exit_day >= 1, so a position opened on day dt never exits on day dt (T+1).
        still = []
        for pos in active:
            if dt >= pos["exit_dt"]:
                cash += pos["notional"] * (1.0 + pos["final_net"])
            else:
                still.append(pos)
        active = still

        # 2. Compute current equity before new entries (using yesterday's last known mark)
        cur_mv = sum(pos["last_mv"] for pos in active)
        cur_eq = cash + cur_mv

        # 3. Open new positions scheduled for today
        cands = cand_by_day.get(dt, [])
        cnt = 0
        for i in cands:
            if cnt >= maxday or len(active) >= maxpos:
                break
            rk = risk_map.get(env_arr[i], 0.0)
            if rk <= 0:
                continue
            w = min(poscap, rk / ew_arr[i])
            cur_gross = sum(pos["notional"] for pos in active) / max(cur_eq, 1e-9)
            if cur_gross + w > grosscap:
                continue
            notional = min(cur_eq * w, cash)
            if notional <= 1e-6:
                continue
            ed = int(exd_arr[i])
            exit_dt = int(DT_INT[i, min(ed, int(VLEN[i]) - 1)])
            cash -= notional
            # Build fast date -> C_rel lookup for holding period
            klen = min(ed + 1, int(VLEN[i]))
            dmap = dict(zip(DT_INT[i, :klen].tolist(), C_rel[i, :klen].tolist()))
            active.append(dict(
                i=i, notional=notional, exit_dt=exit_dt,
                final_net=float(net_arr[i]), dmap=dmap, last_mv=notional,
            ))
            taken_R.append(float(R_arr[i]))
            taken_net.append(float(net_arr[i]))
            cnt += 1

        # 4. Mark active positions to today's close
        mv_today = 0.0
        for pos in active:
            r_today = pos["dmap"].get(dt)
            if r_today is not None and np.isfinite(r_today):
                pos["last_mv"] = pos["notional"] * (1.0 + r_today)
            mv_today += pos["last_mv"]
        nav = cash + mv_today
        nav_series[t_i] = nav
        expo_series[t_i] = mv_today / max(nav, 1e-9)

    # Settle remaining at end
    s = pd.Series(nav_series, index=pd.to_datetime(cal, unit="D"))
    rets = s.pct_change().dropna()
    yrs = (s.index[-1] - s.index[0]).days / 365.25
    cagr = (s.iloc[-1] / s.iloc[0]) ** (1.0 / yrs) - 1.0
    maxdd = (s / s.cummax() - 1.0).min()
    vol = rets.std() * np.sqrt(244)
    sharpe = (rets.mean() * 244) / vol if vol > 0 else np.nan
    calmar = cagr / abs(maxdd) if maxdd < 0 else np.nan
    return dict(
        taken=len(taken_R), final=float(s.iloc[-1]), cagr=float(cagr),
        maxdd_mtm=float(maxdd), sharpe=float(sharpe), calmar=float(calmar),
        avg_expo=float(np.mean(expo_series)),
        exp_R=float(np.mean(taken_R)) if taken_R else np.nan,
        win=float(np.mean(np.array(taken_net) > 0)) if taken_net else np.nan,
    )


def audit_three_pattern_close_ld():
    """Check if 三形态 (executable_signals.csv) has close-at-limit-down exits that executable.py missed."""
    ex = pd.read_csv(RV2 / "results" / "executable_signals.csv", parse_dates=["signal_date", "buy_date", "exit_date"])
    ex = ex[ex["skip_reason"].fillna("") == ""].copy().reset_index(drop=True)
    # Check exit days against local qfq data
    close_ld_hits = 0
    total_checked = 0
    extra_loss_list = []
    cache = {}
    for _, r in ex.iterrows():
        sym = r["sym"]
        if sym not in cache:
            cache[sym] = LD.load_qfq_df(sym, min_bars=50)
        df = cache[sym]
        if df is None:
            continue
        dates = pd.to_datetime(df["date"]).dt.normalize().values
        ed = np.datetime64(pd.Timestamp(r["exit_date"]).normalize())
        pos = np.where(dates == ed)[0]
        if len(pos) == 0:
            continue
        i = int(pos[0])
        total_checked += 1
        if i <= 0:
            continue
        c, l, o, pc = df["close"].iloc[i], df["low"].iloc[i], df["open"].iloc[i], df["close"].iloc[i - 1]
        lim = float(limit_pct_arr(sym, np.array([ed]))[0])
        chg_c = c / pc - 1.0
        is_close_ld = (abs(c - l) <= 1e-6 * c) and (chg_c <= -(lim - 0.006))
        is_ow = (abs(o - df["high"].iloc[i]) <= 1e-6 * o) and (abs(o - l) <= 1e-6 * o)
        # If it closed at LD (non-one-word) on expiry or stop day, check next-day open gap
        if is_close_ld and not is_ow and i + 1 < len(df):
            close_ld_hits += 1
            next_gap = df["open"].iloc[i + 1] / c - 1.0
            extra_loss_list.append((sym, r["form"], str(r["exit_date"])[:10], r["exit_reason"], chg_c, next_gap))
    return total_checked, close_ld_hits, extra_loss_list


def main():
    meta = pd.read_csv(PSF / "platform_forward20_meta.csv", parse_dates=["entry_date"])
    q = pd.read_csv(PSF / "platform_ta_trades.csv", parse_dates=["entry_date", "date"])
    j = meta.merge(q.drop(columns=["breadth60", "year"]), on=["sym", "entry_date"], how="left")
    j["wave"] = (
        (j["year"] == 2015)
        | ((j["entry_date"] >= "2019-02-01") & (j["entry_date"] <= "2019-04-30"))
        | ((j["entry_date"] >= "2024-09-01") & (j["entry_date"] <= "2024-11-30"))
    )

    print("Loading/building 65-day exact daily OHLCV paths for 9,790 signals...", flush=True)
    paths = build_or_load_paths(j)
    print(f"Valid>=20d: {(paths['valid_len'] >= 20).sum()}/{len(j)}, entry one-word limit-up: {paths['entry_ow_lu'].sum()}", flush=True)

    pivot_ret = -j["entry_width"].values
    Runit = j["entry_width"].values
    amt20 = j["amt20"].values

    tiers = [
        ("T0_原基线(收即卖+无跳空+0.30%)", "T0_baseline", 0.003),
        ("T1_收盘卖+跳空+跌停顺延+0.30%", "T1_close_ld_gap", 0.003),
        ("T2_次日开卖+跳空+跌停顺延+0.30%", "T2_nextopen_ld_gap", 0.003),
        ("T3_收盘卖+跳空+跌停+0.60%滑点", "T1_close_ld_gap", 0.006),
        ("T4_次日开卖+跳空+跌停+0.60%滑点", "T2_nextopen_ld_gap", 0.006),
        ("T5_次日开卖+流动性分层冲击成本", "T5_tiered_impact", 0.003),
    ]

    sim_results = {}
    rows = []
    gates = {
        "全池v2": np.ones(len(j), bool),
        "非C(S+A+B)": (j["env"] != "C").values,
        "S+A(b>0.8)": (j["breadth60"] > 0.8).values,
        "非C·剔三波": ((j["env"] != "C") & (~j["wave"])).values,
        "非C·2017后": ((j["env"] != "C") & (j["year"] >= 2017)).values,
        "C级": (j["env"] == "C").values,
    }

    for tname, mode, fee in tiers:
        res = simulate_tier(paths, pivot_ret, Runit, amt20, mode=mode, fee_rt=fee)
        sim_results[tname] = res
        for gl, mask in gates.items():
            m = mask & np.isfinite(res["R"])
            R = res["R"][m]
            net = res["net"][m]
            dates = j["entry_date"].values[m]
            day_eq = pd.Series(R).groupby(dates).mean().mean()
            rows.append(dict(
                tier=tname, gate=gl, n=int(m.sum()),
                exp_R=float(R.mean()), med_R=float(np.median(R)),
                day_eq_R=float(day_eq),
                avg_ret_pct=float(net.mean() * 100),
                win_pct=float((net > 0).mean() * 100),
                p_le_m1R=float((R <= -1).mean() * 100),
                p_le_m2R=float((R <= -2).mean() * 100),
                worst_1pct_R=float(np.quantile(R, 0.01)),
                ld_def_pct=float((res["ld_def"][m] > 0).mean() * 100),
                gap_stop_pct=float(res["gap_stop"][m].mean() * 100),
            ))

    df_t = pd.DataFrame(rows)
    df_t.to_csv(OUT / "exp2_execution_tiers.csv", index=False)
    pd.set_option("display.width", 260)
    pd.set_option("display.max_columns", 25)
    print("\n" + "=" * 95)
    print("PART A: 站稳跟随 执行摩擦压力测试 (按环境分层)")
    print("=" * 95)
    for gl in ["全池v2", "非C(S+A+B)", "S+A(b>0.8)", "非C·剔三波", "非C·2017后", "C级"]:
        sub = df_t[df_t["gate"] == gl].drop(columns=["gate"]).round(3)
        print(f"\n--- {gl} ---")
        print(sub.to_string(index=False))

    # =========================================================================
    # PART B: Liquidity (amt20) Stratification under T0 vs T4 vs T5
    # =========================================================================
    print("\n" + "=" * 95)
    print("PART B: 流动性 (amt20) 分层检验 —— 小盘溢价 vs 冲击成本")
    print("=" * 95)
    r0 = sim_results["T0_原基线(收即卖+无跳空+0.30%)"]
    r2 = sim_results["T2_次日开卖+跳空+跌停顺延+0.30%"]
    r4 = sim_results["T4_次日开卖+跳空+跌停+0.60%滑点"]
    r5 = sim_results["T5_次日开卖+流动性分层冲击成本"]

    buckets = [
        ("amt20 < 0.3亿", amt20 < 30e6),
        ("0.3 ~ 0.5亿", (amt20 >= 30e6) & (amt20 < 50e6)),
        ("0.5 ~ 1.15亿", (amt20 >= 50e6) & (amt20 <= 115e6)),
        ("1.15 ~ 2.5亿", (amt20 > 115e6) & (amt20 <= 250e6)),
        ("amt20 > 2.5亿", amt20 > 250e6),
        ("门槛: >= 0.5亿(5000万)", amt20 >= 50e6),
        ("门槛: >= 1.0亿", amt20 >= 100e6),
    ]
    liq_rows = []
    for gl, gmask in [("全池v2", np.ones(len(j), bool)), ("非C(S+A+B)", (j["env"] != "C").values)]:
        for blab, bmask in buckets:
            m = gmask & bmask & np.isfinite(r0["R"])
            liq_rows.append(dict(
                gate=gl, bucket=blab, n=int(m.sum()), share_pct=float(m.sum() / gmask.sum() * 100),
                T0_R=float(r0["R"][m].mean()),
                T2_R=float(r2["R"][m].mean()),
                T4_R=float(r4["R"][m].mean()),
                T5_R=float(r5["R"][m].mean()),
                T0_dayeq=float(pd.Series(r0["R"][m]).groupby(j["entry_date"].values[m]).mean().mean()),
                T4_dayeq=float(pd.Series(r4["R"][m]).groupby(j["entry_date"].values[m]).mean().mean()),
                T5_dayeq=float(pd.Series(r5["R"][m]).groupby(j["entry_date"].values[m]).mean().mean()),
            ))
    df_l = pd.DataFrame(liq_rows)
    df_l.to_csv(OUT / "exp2_liquidity_buckets.csv", index=False)
    print(df_l.round(3).to_string(index=False))

    # =========================================================================
    # PART C: True Daily MTM Portfolio Simulation (Realized vs MTM Drawdown!)
    # =========================================================================
    print("\n" + "=" * 95)
    print("PART C: 站稳跟随 真实逐日盯市 (True MTM) 账户组合模拟 (2009-2026 & 2017-2026)")
    print("=" * 95)
    mkt = pd.read_csv(LD.latest_market_csv(), parse_dates=["date"]).sort_values("date")
    mkt_dates = mkt["date"].dt.normalize().values

    rm_025 = {"S": 0.0025, "A": 0.00125, "B": 0.00125, "C": 0.0}
    rm_050 = {"S": 0.0050, "A": 0.00250, "B": 0.00250, "C": 0.0}
    port_rows = []
    for per_lab, pmask in [("2009-2026", np.ones(len(j), bool)), ("2017-2026", (j["year"] >= 2017).values)]:
        for tname in [
            "T0_原基线(收即卖+无跳空+0.30%)",
            "T1_收盘卖+跳空+跌停顺延+0.30%",
            "T2_次日开卖+跳空+跌停顺延+0.30%",
            "T4_次日开卖+跳空+跌停+0.60%滑点",
            "T5_次日开卖+流动性分层冲击成本",
        ]:
            for rlab, rm in [("S0.25/AB0.125(大额优先)", rm_025), ("S0.50/AB0.250(大额优先)", rm_050)]:
                res_p = sim_true_mtm_portfolio(j, paths, sim_results[tname], mkt_dates, pmask, rm, sort="amt")
                port_rows.append(dict(period=per_lab, tier=tname, rule=rlab, **res_p))
            # Also random selection 10-seed average for S0.50 under T0 and T4
            if tname in ("T0_原基线(收即卖+无跳空+0.30%)", "T4_次日开卖+跳空+跌停+0.60%滑点"):
                rs = [sim_true_mtm_portfolio(j, paths, sim_results[tname], mkt_dates, pmask, rm_050, sort="rand", seed=s, min_amt=50e6) for s in range(10)]
                avg_r = {k: float(np.mean([x[k] for x in rs])) for k in rs[0]}
                port_rows.append(dict(period=per_lab, tier=tname, rule="S0.50/AB0.250(随机选+amt≥50M,10次均值)", **avg_r))
    df_p = pd.DataFrame(port_rows)
    df_p.to_csv(OUT / "exp2_true_mtm_portfolio.csv", index=False)
    show_p = df_p.copy()
    for c in ["cagr", "maxdd_mtm", "avg_expo", "win"]:
        show_p[c] = (show_p[c] * 100).round(2)
    for c in ["final", "sharpe", "calmar", "exp_R"]:
        show_p[c] = show_p[c].round(3)
    print(show_p.to_string(index=False))

    # =========================================================================
    # PART D: Extra Execution Audit on 三形态 (Close-at-Limit-Down check)
    # =========================================================================
    print("\n" + "=" * 95)
    print("PART D: 三形态 (1,004笔) 收盘封跌停额外核查 (补充 executable.py)")
    print("=" * 95)
    n_chk, n_hits, hit_list = audit_three_pattern_close_ld()
    print(f"核查笔数: {n_chk}, 退出日非一字但收盘封跌停笔数: {n_hits} ({n_hits/max(n_chk,1)*100:.2f}%)")
    if hit_list:
        hd = pd.DataFrame(hit_list, columns=["sym", "form", "exit_date", "exit_reason", "exit_day_chg", "next_day_open_gap"])
        print(f"次日开盘平均额外跳空: {hd['next_day_open_gap'].mean()*100:+.2f}%, 中位: {hd['next_day_open_gap'].median()*100:+.2f}%, 最差: {hd['next_day_open_gap'].min()*100:+.2f}%")
        print(hd.head(10).to_string(index=False))


if __name__ == "__main__":
    main()
