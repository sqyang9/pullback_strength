#!/usr/bin/env python3
"""Exp 3: Empirical Stress-Test of All Proposed Optimizations.

Tests (under both Baseline and Realistic T2/T4 execution):
  1. Sector/Industry RS Resonance (point-in-time T-day sector RS20 & RS60 percentile) + Sector Dedup / Cluster Sizing
     for BOTH Stand-Follow and Three-Pattern (Platform/VCP/Trough)
  2. Right-Tail Extension beyond Day 20 (MA10, MA20, 10%/15% Trailing Stop, Hold 40d/60d)
     at BOTH Trade level and True MTM Portfolio level (accounting for 8-slot contention!)
  3. Unifying Environment Gate (S/A/B/C & breadth60) onto Three-Pattern (Platform / VCP / Trough)
  4. Entry Gap Filter (full 2009-2026) & True 1-Hour Intraday Abort Filter (2022-08..2026-12)
     comparing lookahead-open fill vs truly executable 10:30 fill!
  5. Dynamic Drawdown Throttling (5 consecutive losses -> halve risk until equity high)
"""
from __future__ import annotations

import sys
from multiprocessing import Pool
from pathlib import Path
import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
PSF = REPO / "platform_stand_follow_20261225"
RV2 = REPO / "research-v2"
DATA01 = REPO / "01_data"
KDATA_HOUR = REPO.parents[1] / "kdata" / "parquet" / "hour" / "none"
OUT = Path(__file__).resolve().parent

sys.path.insert(0, str(PSF))
import local_data as LD  # noqa: E402
sys.path.insert(0, str(OUT))
import exp2_execution_friction as E2  # noqa: E402


def compute_sector_rs_table() -> pd.DataFrame:
    """Point-in-time cross-sectional sector RS20 and RS60 percentile rank at T-day close (zero lookahead)."""
    sec = pd.read_parquet(DATA01 / "sector_index.parquet", columns=["date", "close", "sector"])
    sec["date"] = pd.to_datetime(sec["date"]).dt.normalize()
    sec = sec.sort_values(["sector", "date"]).drop_duplicates(["sector", "date"])
    g = sec.groupby("sector")["close"]
    sec["sec_ret20"] = g.pct_change(20)
    sec["sec_ret60"] = g.pct_change(60)
    sec["sec_rs20_pct"] = sec.groupby("date")["sec_ret20"].rank(pct=True)
    sec["sec_rs60_pct"] = sec.groupby("date")["sec_ret60"].rank(pct=True)
    return sec[["date", "sector", "sec_ret20", "sec_ret60", "sec_rs20_pct", "sec_rs60_pct"]]


def sim_tail_extension(paths: dict, pivot_ret: np.ndarray, Runit: np.ndarray,
                       ext_mode: str, exec_mode: str = "T1_close_ld_gap", fee_rt: float = 0.003,
                       price_stop: float = 0.08, max_hold: int = 60):
    """4-exit on days 1..19, then at day 19 (20th trading day) optionally extend winners up to max_hold.

    ext_mode:
      - 'cap20': exit at day 19 (original)
      - 'ma10': if C[19] > M10[19], hold until close < MA10 or -8% price stop or max_hold
      - 'ma20': if C[19] > M20[19], hold until close < MA20 or -8% price stop or max_hold
      - 'ma20_be': if C[19] > M20[19] and C[19] > 0, hold until close < MA20 or stop at max(-8%, breakeven 0%)
      - 'trail10': after day 19, hold with 10% trailing stop from peak close (plus -8% price stop)
      - 'trail15': after day 19, hold with 15% trailing stop from peak close (plus -8% price stop)
      - 'hold40': no day-20 exit, just extend up to day 39 (40 trading days)
      - 'hold60': no day-20 exit, just extend up to day 59 (60 trading days)
    """
    O, H, L, C = paths["O"], paths["H"], paths["L"], paths["C"]
    M10, M20 = paths["M10"], paths["M20"]
    OW_LD, CL_LD, VLEN = paths["OW_LD"], paths["CL_LD"], paths["valid_len"]
    n = len(pivot_ret)

    gross = np.full(n, np.nan)
    exit_day = np.full(n, 19, dtype=np.int32)
    kind = np.array(["到期"] * n, dtype=object)

    def defer_from_open(i: int, start_d: int) -> tuple[float, int]:
        vlen = int(VLEN[i])
        d = start_d
        while d < vlen and OW_LD[i, d]:
            d += 1
        if d >= vlen:
            d = vlen - 1
            return float(C[i, d]), d
        return float(O[i, d]), d

    def close_fill(i: int, d: int) -> tuple[float, int]:
        vlen = int(VLEN[i])
        if exec_mode == "T0_baseline":
            return float(C[i, d]), d
        elif exec_mode == "T1_close_ld_gap":
            if CL_LD[i, d] or OW_LD[i, d]:
                return defer_from_open(i, d + 1)
            return float(C[i, d]), d
        else:  # T2/T4 next-day open
            if d + 1 < vlen:
                return defer_from_open(i, d + 1)
            return float(C[i, d]), d

    def stop_fill(i: int, d: int, stop_lvl: float) -> tuple[float, int]:
        if exec_mode == "T0_baseline":
            return stop_lvl, d
        if OW_LD[i, d]:
            return defer_from_open(i, d + 1)
        if O[i, d] <= stop_lvl:
            return float(O[i, d]), d
        return stop_lvl, d

    for i in range(n):
        vlen = int(VLEN[i])
        if vlen < 20:
            continue
        mfe = float(H[i, 0])
        max_c = float(C[i, 0])
        done = False

        # Phase 1: Days 1..19 (same 4-exit rules)
        for d in range(1, 20):
            if H[i, d] > mfe:
                mfe = float(H[i, d])
            if L[i, d] <= -price_stop:
                gross[i], exit_day[i] = stop_fill(i, d, -price_stop)
                kind[i] = "价格止损"
                done = True
                break
            if C[i, d] > max_c:
                max_c = float(C[i, d])
            if d == 19:
                break
            trig = None
            if C[i, d] <= pivot_ret[i]:
                trig = "结构止损"
            elif d <= 5 and C[i, d] < -0.02 and C[i, d - 1] < -0.02 and mfe < 0.03:
                trig = "逻辑止损"
            elif (d == 4 and C[i, d] <= 0.0 and mfe < 0.03) or (d == 9 and C[i, d] < 0.02 and mfe < 0.05):
                trig = "时间止损"
            if trig is not None:
                gross[i], exit_day[i] = close_fill(i, d)
                kind[i] = trig
                done = True
                break

        if done:
            continue

        # At day 19 close (20th day): decide whether to exit or extend
        if ext_mode == "cap20":
            gross[i], exit_day[i] = close_fill(i, 19)
            kind[i] = "到期20日"
            continue

        # Check extension eligibility at day 19 close
        extend = False
        if ext_mode == "ma10":
            extend = np.isfinite(M10[i, 19]) and (C[i, 19] > M10[i, 19])
        elif ext_mode == "ma20":
            extend = np.isfinite(M20[i, 19]) and (C[i, 19] > M20[i, 19])
        elif ext_mode == "ma20_be":
            extend = np.isfinite(M20[i, 19]) and (C[i, 19] > M20[i, 19]) and (C[i, 19] > 0.0)
        elif ext_mode in ("trail10", "trail15", "hold40", "hold60"):
            extend = True

        if not extend:
            gross[i], exit_day[i] = close_fill(i, 19)
            kind[i] = "到期20日(未延长)"
            continue

        # Phase 2: Extended holding days 20 .. min(max_hold, vlen)-1
        lim_d = min(40 if ext_mode == "hold40" else max_hold, vlen)
        for d in range(20, lim_d):
            # Dynamic protective level
            prot = -price_stop
            if ext_mode == "ma20_be":
                prot = 0.0  # breakeven lock
            elif ext_mode == "trail10":
                prot = max(prot, (1.0 + max_c) * 0.90 - 1.0)
            elif ext_mode == "trail15":
                prot = max(prot, (1.0 + max_c) * 0.85 - 1.0)

            if L[i, d] <= prot:
                gross[i], exit_day[i] = stop_fill(i, d, prot)
                kind[i] = "延长保护退出"
                done = True
                break
            if C[i, d] > max_c:
                max_c = float(C[i, d])
            if ext_mode == "ma10" and np.isfinite(M10[i, d]) and C[i, d] < M10[i, d]:
                gross[i], exit_day[i] = close_fill(i, d)
                kind[i] = "破MA10退出"
                done = True
                break
            if ext_mode in ("ma20", "ma20_be") and np.isfinite(M20[i, d]) and C[i, d] < M20[i, d]:
                gross[i], exit_day[i] = close_fill(i, d)
                kind[i] = "破MA20退出"
                done = True
                break

        if not done:
            gross[i], exit_day[i] = close_fill(i, lim_d - 1)
            kind[i] = f"到期{lim_d}日"

    net = gross - fee_rt
    R = net / Runit
    return dict(gross=gross, net=net, R=R, hold=exit_day + 1, exit_day=exit_day, kind=kind)


def sim_portfolio_advanced(j: pd.DataFrame, paths: dict, sim_res: dict, mkt_dates: np.ndarray,
                           mask: np.ndarray, risk_map: dict, sector_arr: np.ndarray,
                           maxpos=8, maxday=3, poscap=0.15, grosscap=0.80,
                           sort="amt", seed=1, min_amt=0.0,
                           max_per_sector_day=99, max_per_sector_open=99,
                           cluster_sector_risk=False, dd_throttle_losses=0):
    """True MTM portfolio with optional sector dedup, cluster risk sizing, and loss-streak throttling."""
    idx = np.where(mask & (j["amt20"].values >= min_amt) & np.isfinite(sim_res["net"]))[0]
    ed_int = pd.to_datetime(j["entry_date"]).dt.normalize().values.astype("datetime64[D]").astype(np.int64)
    if sort == "amt":
        idx = idx[np.lexsort((-j["amt20"].values[idx], ed_int[idx]))]
    else:
        r = np.random.default_rng(seed)
        idx = idx[np.lexsort((r.random(len(idx)), ed_int[idx]))]

    cand_by_day = {}
    for i in idx:
        cand_by_day.setdefault(int(ed_int[i]), []).append(int(i))

    cal = mkt_dates.astype("datetime64[D]").astype(np.int64)
    cal = cal[(cal >= int(ed_int[idx].min())) & (cal <= int(ed_int[idx].max()) + 65)]
    C_rel = paths["C"]
    DT_INT = paths["DT_INT"]
    VLEN = paths["valid_len"]
    env_arr = j["env"].values
    ew_arr = j["entry_width"].values
    net_arr = sim_res["net"]
    R_arr = sim_res["R"]
    exd_arr = sim_res["exit_day"]

    cash = 1.0
    active = []
    nav_series = np.empty(len(cal))
    expo_series = np.empty(len(cal))
    taken_R = []
    taken_net = []

    consec_losses = 0
    throttled = False
    peak_eq = 1.0

    for t_i, dt in enumerate(cal):
        dt = int(dt)
        still = []
        for pos in active:
            if dt >= pos["exit_dt"]:
                cash += pos["notional"] * (1.0 + pos["final_net"])
                if pos["final_net"] <= 0:
                    consec_losses += 1
                else:
                    consec_losses = 0
                if dd_throttle_losses > 0 and consec_losses >= dd_throttle_losses:
                    throttled = True
            else:
                still.append(pos)
        active = still

        cur_mv = sum(pos["last_mv"] for pos in active)
        cur_eq = cash + cur_mv
        if cur_eq >= peak_eq:
            peak_eq = cur_eq
            throttled = False

        cands = cand_by_day.get(dt, [])
        # Pre-count same-day same-sector candidates if cluster_sector_risk
        sec_day_cnt_total = {}
        if cluster_sector_risk:
            for i in cands:
                sc = sector_arr[i]
                sec_day_cnt_total[sc] = sec_day_cnt_total.get(sc, 0) + 1

        cnt = 0
        sec_day_taken = {}
        for i in cands:
            if cnt >= maxday or len(active) >= maxpos:
                break
            sc = sector_arr[i]
            if sec_day_taken.get(sc, 0) >= max_per_sector_day:
                continue
            open_in_sec = sum(1 for p in active if p["sec"] == sc)
            if open_in_sec >= max_per_sector_open:
                continue
            rk = risk_map.get(env_arr[i], 0.0)
            if rk <= 0:
                continue
            if throttled:
                rk *= 0.5
            if cluster_sector_risk and sc != "UNKNOWN":
                rk = rk / max(1, min(maxday, sec_day_cnt_total.get(sc, 1)))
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
            klen = min(ed + 1, int(VLEN[i]))
            dmap = dict(zip(DT_INT[i, :klen].tolist(), C_rel[i, :klen].tolist()))
            active.append(dict(
                i=i, sec=sc, notional=notional, exit_dt=exit_dt,
                final_net=float(net_arr[i]), dmap=dmap, last_mv=notional,
            ))
            taken_R.append(float(R_arr[i]))
            taken_net.append(float(net_arr[i]))
            cnt += 1
            sec_day_taken[sc] = sec_day_taken.get(sc, 0) + 1

        mv_today = 0.0
        for pos in active:
            r_today = pos["dmap"].get(dt)
            if r_today is not None and np.isfinite(r_today):
                pos["last_mv"] = pos["notional"] * (1.0 + r_today)
            mv_today += pos["last_mv"]
        nav = cash + mv_today
        nav_series[t_i] = nav
        expo_series[t_i] = mv_today / max(nav, 1e-9)
        if nav >= peak_eq:
            peak_eq = nav
            throttled = False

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


# ---- 1h Intraday Filter Worker ----
_H1_BY = None


def _init_h1(by):
    global _H1_BY
    _H1_BY = by


def _extract_1h_sym(sym: str):
    fp = KDATA_HOUR / sym[:2].upper() / f"{sym[2:]}.parquet"
    if not fp.is_file():
        return []
    df = pd.read_parquet(fp, columns=["datetime", "open", "high", "low", "close"])
    df["dt"] = pd.to_datetime(df["datetime"])
    df["d"] = df["dt"].dt.normalize()
    df = df.sort_values("dt")
    # Also load raw daily to get exact unadjusted prev_close (since 1h is unadjusted!)
    raw = LD.load_raw_df(sym, min_bars=10)
    if raw is None:
        return []
    raw_c = dict(zip(raw["date"].values, raw["close"].values))
    raw_o = dict(zip(raw["date"].values, raw["open"].values))
    # Map each day to its previous trading day close
    rdates = raw["date"].values
    rclose = raw["close"].values
    prev_c_map = {rdates[i]: rclose[i - 1] for i in range(1, len(rdates))}

    # Group 1h bars by date
    grouped = {d: g for d, g in df.groupby("d")}
    out = []
    for row_idx, ed in _H1_BY[sym]:
        g = grouped.get(ed)
        pc = prev_c_map.get(ed)
        day_o = raw_o.get(ed)
        if g is None or len(g) < 1 or pc is None or pc <= 0 or day_o is None or day_o <= 0:
            continue
        b1 = g.iloc[0]
        # Verify 1h bar open matches raw daily open within 1.5% (no split mismatch)
        if abs(b1["open"] / day_o - 1.0) > 0.015:
            continue
        gap_o = float(b1["open"] / pc - 1.0)
        h1_vs_pc = float(b1["close"] / pc - 1.0)
        h1_vs_open = float(b1["close"] / b1["open"] - 1.0)
        h1_low_vs_pc = float(b1["low"] / pc - 1.0)
        out.append((row_idx, gap_o, h1_vs_pc, h1_vs_open, h1_low_vs_pc))
    return out


def main():
    meta = pd.read_csv(PSF / "platform_forward20_meta.csv", parse_dates=["entry_date"])
    q = pd.read_csv(PSF / "platform_ta_trades.csv", parse_dates=["entry_date", "date"])
    j = meta.merge(q.drop(columns=["breadth60", "year"]), on=["sym", "entry_date"], how="left")
    j["date"] = pd.to_datetime(j["date"]).dt.normalize()
    j["entry_date"] = pd.to_datetime(j["entry_date"]).dt.normalize()
    j["wave"] = (
        (j["year"] == 2015)
        | ((j["entry_date"] >= "2019-02-01") & (j["entry_date"] <= "2019-04-30"))
        | ((j["entry_date"] >= "2024-09-01") & (j["entry_date"] <= "2024-11-30"))
    )

    paths = E2.build_or_load_paths(j)
    pivot_ret = -j["entry_width"].values
    Runit = j["entry_width"].values
    amt20 = j["amt20"].values

    r_t0 = E2.simulate_tier(paths, pivot_ret, Runit, amt20, "T0_baseline", 0.003)
    r_t1 = E2.simulate_tier(paths, pivot_ret, Runit, amt20, "T1_close_ld_gap", 0.003)
    r_t4 = E2.simulate_tier(paths, pivot_ret, Runit, amt20, "T2_nextopen_ld_gap", 0.006)
    j["R_T0"] = r_t0["R"]
    j["R_T1"] = r_t1["R"]
    j["R_T4"] = r_t4["R"]

    # Attach sector & point-in-time sector RS (strictly T-day close!)
    ss = pd.read_parquet(DATA01 / "stock_sector.parquet")
    ss["sym"] = ss["market"].str.lower() + ss["code"].astype(str).str.zfill(6)
    stock_sec = dict(zip(ss["sym"], ss["sector"]))
    j["sector"] = j["sym"].map(stock_sec).fillna("UNKNOWN")
    sec_rs = compute_sector_rs_table()
    j = j.merge(sec_rs, on=["date", "sector"], how="left")

    pd.set_option("display.width", 260)
    pd.set_option("display.max_columns", 25)

    # =========================================================================
    # OPT 1A: Sector RS Resonance on Stand-Follow
    # =========================================================================
    print("=" * 95)
    print("OPT 1A: 行业/板块 RS 共振检验 —— 站稳跟随 (T日收盘板块RS分位, 零未来函数)")
    print("=" * 95)
    rows_s1 = []
    for col, col_lab in [("sec_rs20_pct", "板块20日RS分位"), ("sec_rs60_pct", "板块60日RS分位")]:
        for gl, gmask in [
            ("全池v2", np.ones(len(j), bool)),
            ("非C(S+A+B)", (j["env"] != "C").values),
            ("非C·剔三波", ((j["env"] != "C") & (~j["wave"])).values),
            ("非C·2017后", ((j["env"] != "C") & (j["year"] >= 2017)).values),
        ]:
            for blab, bmask in [
                ("Top 30%(≥0.70)", j[col].values >= 0.70),
                ("中游(0.30-0.70)", (j[col].values >= 0.30) & (j[col].values < 0.70)),
                ("Bottom 30%(<0.30)", j[col].values < 0.30),
                ("全样本(有板块)", j[col].notna().values),
            ]:
                m = gmask & bmask & np.isfinite(j["R_T4"].values)
                if m.sum() == 0:
                    continue
                d = j[m]
                rows_s1.append(dict(
                    metric=col_lab, gate=gl, bin=blab, n=int(m.sum()),
                    T0_R=d["R_T0"].mean(), T4_R=d["R_T4"].mean(),
                    T0_dayeq=d.groupby("entry_date")["R_T0"].mean().mean(),
                    T4_dayeq=d.groupby("entry_date")["R_T4"].mean().mean(),
                    excess20_pct=d["excess20"].mean() * 100,
                ))
    df_s1 = pd.DataFrame(rows_s1)
    df_s1.to_csv(OUT / "exp3_sector_rs_stand_follow.csv", index=False)
    print(df_s1.round(3).to_string(index=False))

    # =========================================================================
    # OPT 1B: Sector RS Resonance on Three-Pattern (Platform / VCP / Trough)
    # =========================================================================
    print("\n" + "=" * 95)
    print("OPT 1B: 行业/板块 RS 共振检验 —— 三形态 (平台 / VCP / trough)")
    print("=" * 95)
    ex = pd.read_csv(OUT / "exp1_three_pattern_trades_enriched.csv", parse_dates=["signal_date", "buy_date", "exit_date"])
    ex["sector"] = ex["sym"].map(stock_sec).fillna("UNKNOWN")
    ex = ex.merge(sec_rs.rename(columns={"date": "signal_date"}), on=["signal_date", "sector"], how="left")
    rows_s2 = []
    for form in ["平台", "VCP", "trough", "合计"]:
        fmask = np.ones(len(ex), bool) if form == "合计" else (ex["form"] == form).values
        for col, col_lab in [("sec_rs20_pct", "板块20日RS"), ("sec_rs60_pct", "板块60日RS")]:
            for blab, bmask in [
                ("Top 30%(≥0.70)", ex[col].values >= 0.70),
                ("中游(0.30-0.70)", (ex[col].values >= 0.30) & (ex[col].values < 0.70)),
                ("Bottom 30%(<0.30)", ex[col].values < 0.30),
            ]:
                m = fmask & bmask
                if m.sum() == 0:
                    continue
                d = ex[m]
                d17 = d[d["year"] >= 2017]
                rows_s2.append(dict(
                    form=form, metric=col_lab, bin=blab, n=len(d),
                    R_net30=d["r_中性0.30%"].mean(),
                    R_2017=d17["r_中性0.30%"].mean() if len(d17) else np.nan,
                    n_2017=len(d17),
                    win_pct=(d["r_中性0.30%"] > 0).mean() * 100,
                    ex_sec_pct=(d["ret_net30"] - d["bm_同行业"]).mean() * 100,
                    ex_ew_pct=(d["ret_net30"] - d["bm_全A等权"]).mean() * 100,
                ))
    df_s2 = pd.DataFrame(rows_s2)
    df_s2.to_csv(OUT / "exp3_sector_rs_three_pattern.csv", index=False)
    print(df_s2.round(3).to_string(index=False))

    # =========================================================================
    # OPT 2: Right-Tail Extension (Day 20 -> MA10 / MA20 / Trailing10 / Trailing15 / 40d / 60d)
    # =========================================================================
    print("\n" + "=" * 95)
    print("OPT 2: 右尾延长持有检验 (20日硬截断 vs MA10/MA20/移动止盈延长至60日) — 单笔 & 真实MTM组合")
    print("=" * 95)
    mkt = pd.read_csv(LD.latest_market_csv(), parse_dates=["date"]).sort_values("date")
    mkt_dates = mkt["date"].dt.normalize().values
    rm_050 = {"S": 0.0050, "A": 0.00250, "B": 0.00250, "C": 0.0}
    sec_arr = j["sector"].values

    ext_modes = [
        ("cap20(原20日到期)", "cap20"),
        ("MA10延长(收>MA10延至60日)", "ma10"),
        ("MA20延长(收>MA20延至60日)", "ma20"),
        ("MA20延长+保本锁", "ma20_be"),
        ("10%移动止盈延长至60日", "trail10"),
        ("15%移动止盈延长至60日", "trail15"),
        ("直接延至40日", "hold40"),
        ("直接延至60日", "hold60"),
    ]
    rows_ext = []
    for exec_lab, emode, efee in [
        ("T1_收盘卖+跳空+跌停+0.30%", "T1_close_ld_gap", 0.003),
        ("T4_次日开卖+跳空+跌停+0.60%", "T2_nextopen_ld_gap", 0.006),
    ]:
        for elab, ext_m in ext_modes:
            sr = sim_tail_extension(paths, pivot_ret, Runit, ext_m, exec_mode=emode, fee_rt=efee)
            m_nc = (j["env"] != "C").values & np.isfinite(sr["R"])
            m_ex = m_nc & (~j["wave"].values)
            R_nc = sr["R"][m_nc]
            h_nc = sr["hold"][m_nc]
            dayeq_nc = pd.Series(R_nc).groupby(j["entry_date"].values[m_nc]).mean().mean()
            # Portfolio simulation (full 2009-2026, S0.50/AB0.25/C0, amt sort)
            p_full = sim_portfolio_advanced(j, paths, sr, mkt_dates, np.ones(len(j), bool), rm_050, sec_arr)
            p_17 = sim_portfolio_advanced(j, paths, sr, mkt_dates, (j["year"] >= 2017).values, rm_050, sec_arr)
            rows_ext.append(dict(
                exec=exec_lab, ext=elab,
                nc_R=float(R_nc.mean()), nc_dayeq_R=float(dayeq_nc),
                nc_exwave_R=float(sr["R"][m_ex].mean()),
                nc_hold=float(h_nc.mean()),
                nc_R_per10d=float(R_nc.mean() / h_nc.mean() * 10),
                p_R3_pct=float((R_nc >= 3).mean() * 100),
                port_taken=p_full["taken"],
                port_cagr_pct=p_full["cagr"] * 100,
                port_dd_pct=p_full["maxdd_mtm"] * 100,
                port_sharpe=p_full["sharpe"],
                port_expo_pct=p_full["avg_expo"] * 100,
                p17_cagr_pct=p_17["cagr"] * 100,
                p17_sharpe=p_17["sharpe"],
            ))
    df_ext = pd.DataFrame(rows_ext)
    df_ext.to_csv(OUT / "exp3_tail_extension.csv", index=False)
    print(df_ext.round(3).to_string(index=False))

    # =========================================================================
    # OPT 3: Unifying Environment Gate (S/A/B/C & breadth60) onto Three-Pattern
    # =========================================================================
    print("\n" + "=" * 95)
    print("OPT 3: 环境门 (S/A/B/C & breadth60) 统一到三形态 (平台 / VCP / trough) 检验")
    print("=" * 95)
    rows_e3 = []
    for form in ["平台", "VCP", "trough"]:
        fmask = (ex["form"] == form).values
        for gl, gmask in [
            ("全部", np.ones(len(ex), bool)),
            ("非C(S+A+B)", (ex["env"] != "C").values),
            ("S+A(b>0.8)", (ex["breadth60"] > 0.8).values),
            ("C级", (ex["env"] == "C").values),
            ("breadth>0.5", (ex["breadth60"] > 0.5).values),
            ("breadth<=0.5", (ex["breadth60"] <= 0.5).values),
            ("breadth<0.3(深熊)", (ex["breadth60"] < 0.3).values),
        ]:
            m = fmask & gmask
            if m.sum() == 0:
                continue
            d = ex[m]
            d17 = d[d["year"] >= 2017]
            rows_e3.append(dict(
                form=form, env_gate=gl, n=len(d), share_pct=len(d) / fmask.sum() * 100,
                R_net30=d["r_中性0.30%"].mean(),
                win_pct=(d["r_中性0.30%"] > 0).mean() * 100,
                n_2017=len(d17),
                R_2017=d17["r_中性0.30%"].mean() if len(d17) else np.nan,
                ex_sec_pct=(d["ret_net30"] - d["bm_同行业"]).mean() * 100,
            ))
    df_e3 = pd.DataFrame(rows_e3)
    df_e3.to_csv(OUT / "exp3_env_gate_three_pattern.csv", index=False)
    print(df_e3.round(3).to_string(index=False))

    # =========================================================================
    # OPT 4: Entry Gap (2009-2026) & True 1h Intraday Abort Filter (2022-08..2026-12)
    # =========================================================================
    print("\n" + "=" * 95)
    print("OPT 4A: 次日开盘跳空 (entry_gap) 分层检验 — 全期 2009-2026 (站稳跟随)")
    print("=" * 95)
    gap = j["entry_gap"].values
    gap_bins = [
        ("跳空 < -2%", gap < -0.02),
        ("-2% ~ 0%", (gap >= -0.02) & (gap < 0.0)),
        ("0% ~ +1%", (gap >= 0.0) & (gap < 0.01)),
        ("+1% ~ +2%", (gap >= 0.01) & (gap < 0.02)),
        ("+2% ~ +3%", (gap >= 0.02) & (gap <= 0.03)),
        ("跳空 > +3%", gap > 0.03),
        ("保留: gap <= +3%", gap <= 0.03),
        ("保留: -2% <= gap <= +3%", (gap >= -0.02) & (gap <= 0.03)),
    ]
    rows_gap = []
    for gl, gmask in [("全池v2", np.ones(len(j), bool)), ("非C(S+A+B)", (j["env"] != "C").values)]:
        for blab, bmask in gap_bins:
            m = gmask & bmask & np.isfinite(j["R_T4"].values)
            d = j[m]
            rows_gap.append(dict(
                gate=gl, gap_bin=blab, n=int(m.sum()), share_pct=m.sum() / gmask.sum() * 100,
                T0_R=d["R_T0"].mean(), T4_R=d["R_T4"].mean(),
                T4_win_pct=(r_t4["net"][m] > 0).mean() * 100,
                p_le_m1R_pct=(r_t4["R"][m] <= -1).mean() * 100,
                mfe20_pct=d["mfe20"].mean() * 100,
            ))
    df_gap = pd.DataFrame(rows_gap)
    df_gap.to_csv(OUT / "exp3_entry_gap.csv", index=False)
    print(df_gap.round(3).to_string(index=False))

    print("\n" + "=" * 95)
    print("OPT 4B: 1小时线首小时放弃过滤检验 (2022-08-16 ~ 2026-12-25, 区分'09:30偷看' vs '10:30真实成交')")
    print("=" * 95)
    sub_mask = (j["entry_date"] >= "2022-08-17").values & np.isfinite(r_t4["R"])
    sub_idx = np.where(sub_mask)[0]
    by_h1 = {}
    for i in sub_idx:
        by_h1.setdefault(j["sym"].iloc[i], []).append((int(i), j["entry_date"].iloc[i]))
    with Pool(8, initializer=_init_h1, initargs=(by_h1,)) as pool:
        h1_res = [x for out in pool.imap_unordered(_extract_1h_sym, list(by_h1.keys()), chunksize=25) for x in out]

    h1_df = pd.DataFrame(h1_res, columns=["idx", "gap_o", "h1_vs_pc", "h1_vs_open", "h1_low_vs_pc"]).set_index("idx")
    print(f"2022-08后信号数: {len(sub_idx)}, 成功匹配1h首根K线: {len(h1_df)} ({len(h1_df)/len(sub_idx)*100:.1f}%)")
    if len(h1_df) > 50:
        hi = h1_df.index.values
        # Compute TRUE executable return if you wait until 10:30 close (bar1 close) to enter!
        # Since r_t4['gross'] = exit_price / open[e] - 1, buying at bar1_close = open[e] * (1 + h1_vs_open)
        # gives gross_1030 = (1 + gross_open) / (1 + h1_vs_open) - 1, and new structure width = (bar1_close - pivot)/bar1_close
        # Wait: keep same 1R = original entry_width or recomputed? Show BOTH!
        gross_open = r_t4["gross"][hi]
        h1_ret = h1_df["h1_vs_open"].values
        gross_1030 = (1.0 + gross_open) / (1.0 + h1_ret) - 1.0
        net_open = gross_open - 0.006
        net_1030 = gross_1030 - 0.006
        R_open = net_open / Runit[hi]
        R_1030 = net_1030 / Runit[hi]  # normalized by same planned R unit for clean comparison

        h1_df["env"] = j["env"].values[hi]
        h1_df["R_open_T4"] = R_open
        h1_df["R_1030_T4"] = R_1030
        h1_df["net_open"] = net_open
        h1_df["net_1030"] = net_1030

        rules_h1 = [
            ("全部(无1h过滤)", np.ones(len(h1_df), bool)),
            ("仅过滤开盘跳空>3%(09:30可执行)", h1_df["gap_o"].values <= 0.03),
            ("过滤首小时收<昨收-2%", h1_df["h1_vs_pc"].values >= -0.02),
            ("过滤跳空>3% OR 首小时<昨收-2%(评论建议)", (h1_df["gap_o"].values <= 0.03) & (h1_df["h1_vs_pc"].values >= -0.02)),
            ("被评论规则砍掉的票(对照)", ~((h1_df["gap_o"].values <= 0.03) & (h1_df["h1_vs_pc"].values >= -0.02))),
            ("首小时阳线(h1_close >= open)", h1_df["h1_vs_open"].values >= 0.0),
            ("首小时阴线(h1_close < open)", h1_df["h1_vs_open"].values < 0.0),
        ]
        rows_h1 = []
        for gl, gmask in [("2022-08后全池", np.ones(len(h1_df), bool)), ("2022-08后非C", (h1_df["env"] != "C").values)]:
            for rlab, rmask in rules_h1:
                m = gmask & rmask
                if m.sum() == 0:
                    continue
                rows_h1.append(dict(
                    gate=gl, rule=rlab, n=int(m.sum()), share_pct=m.sum() / gmask.sum() * 100,
                    R_at_0930_lookahead=float(h1_df["R_open_T4"].values[m].mean()),
                    R_at_1030_exec=float(h1_df["R_1030_T4"].values[m].mean()),
                    p_le_m1R_0930=float((h1_df["R_open_T4"].values[m] <= -1).mean() * 100),
                    p_le_m1R_1030=float((h1_df["R_1030_T4"].values[m] <= -1).mean() * 100),
                    h1_slip_pct=float(h1_df["h1_vs_open"].values[m].mean() * 100),
                ))
        df_h1 = pd.DataFrame(rows_h1)
        df_h1.to_csv(OUT / "exp3_1h_filter.csv", index=False)
        print(df_h1.round(3).to_string(index=False))

    # =========================================================================
    # OPT 5: Sector Dedup, Cluster Sizing, and 5-Loss Drawdown Throttling (True MTM Portfolio)
    # =========================================================================
    print("\n" + "=" * 95)
    print("OPT 5: 组合风控优化检验 (行业去重 / 信号簇合风险 / 连亏5笔减半) — 站稳跟随 T4 真实MTM")
    print("=" * 95)
    rows_p5 = []
    for per_lab, pmask in [("2009-2026", np.ones(len(j), bool)), ("2017-2026", (j["year"] >= 2017).values)]:
        configs = [
            ("基线: S0.50/AB0.25(T4)", dict(max_per_sector_day=99, max_per_sector_open=99, cluster_sector_risk=False, dd_throttle_losses=0, min_amt=0)),
            ("+ 流动性≥5000万", dict(max_per_sector_day=99, max_per_sector_open=99, cluster_sector_risk=False, dd_throttle_losses=0, min_amt=50e6)),
            ("+ 每日同行业限1只", dict(max_per_sector_day=1, max_per_sector_open=99, cluster_sector_risk=False, dd_throttle_losses=0, min_amt=50e6)),
            ("+ 持仓同行业限1只", dict(max_per_sector_day=1, max_per_sector_open=1, cluster_sector_risk=False, dd_throttle_losses=0, min_amt=50e6)),
            ("+ 同日同行业合1风险单位", dict(max_per_sector_day=99, max_per_sector_open=99, cluster_sector_risk=True, dd_throttle_losses=0, min_amt=50e6)),
            ("+ 连亏5笔减半(创新高恢复)", dict(max_per_sector_day=99, max_per_sector_open=99, cluster_sector_risk=False, dd_throttle_losses=5, min_amt=50e6)),
            ("+ 行业限1只 + 连亏5笔减半", dict(max_per_sector_day=1, max_per_sector_open=2, cluster_sector_risk=False, dd_throttle_losses=5, min_amt=50e6)),
        ]
        for clab, kw in configs:
            rp = sim_portfolio_advanced(j, paths, r_t4, mkt_dates, pmask, rm_050, sec_arr, **kw)
            rows_p5.append(dict(period=per_lab, config=clab, **rp))
    df_p5 = pd.DataFrame(rows_p5)
    df_p5.to_csv(OUT / "exp3_portfolio_risk_opts.csv", index=False)
    sp5 = df_p5.copy()
    for c in ["cagr", "maxdd_mtm", "avg_expo", "win"]:
        sp5[c] = (sp5[c] * 100).round(2)
    for c in ["final", "sharpe", "calmar", "exp_R"]:
        sp5[c] = sp5[c].round(3)
    print(sp5.to_string(index=False))


if __name__ == "__main__":
    main()
