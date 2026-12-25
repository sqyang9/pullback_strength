#!/usr/bin/env python3
"""K2 Step 2: Deep Robustness Sweep of Macro Breadth Engine, Stock Sleeve Risk Layer, & Dual-Engine 口径二.

Tests strictly across:
  - TRAIN: 2009-01-01 .. 2016-12-31
  - OOS10: 2017-01-01 .. 2026-12-25 (10 full years!)
  - OOS6:  2021-01-01 .. 2026-12-25 (recent 6 years!)

Parts:
  1. Breadth Expansion Parameter Smoothness Sweep (N=5..20, threshold 0.75..0.85, multi-horizon ensemble, hysteresis)
  2. Real ETF Verification (inspect & adjust splits on 510300, 510500, 512100, 159915, 512890)
  3. Three-Pattern Stock Sleeve Portfolio-Layer Optimizations (sector cap, trough cap/risk, time20 shadow exit)
     — ZERO change to frozen signal definitions!
  4. Unified Dual-Engine 口径二 Architectures (Pure ETF Core vs 50/50 Core-Satellite vs Idle-Cash Overlay)
     with year-by-year comparison against HS300, ZZ500, ZZ1000, GZ2000 (both 0% cash and 2% MMF cash yield).
"""
from __future__ import annotations

import sys
from pathlib import Path
import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
PSF = REPO / "platform_stand_follow_20261225"
RV2 = REPO / "research-v2"
DATA01 = REPO / "01_data"
KDATA_DAY = REPO.parents[1] / "kdata" / "parquet" / "day" / "none"
OUT = Path(__file__).resolve().parent

sys.path.insert(0, str(PSF))
import local_data as LD  # noqa: E402
sys.path.insert(0, str(OUT))
import exp1_benchmark_etf as E1  # noqa: E402
import k2_step1_macro_discovery as K1  # noqa: E402


def sim_weight_series(idx_df: pd.DataFrame, dates_cal: pd.Series, sig_w_arr: np.ndarray,
                      fee_rt: float = 0.001, cash_rf_ann: float = 0.0) -> pd.DataFrame:
    """Simulate exact T-close signal -> T+1 open execution on a single index with optional hysteresis & cash yield."""
    df = pd.DataFrame({"date": dates_cal, "sig_w": sig_w_arr}).merge(
        idx_df[["date", "open", "close"]], on="date", how="inner"
    ).sort_values("date").reset_index(drop=True)
    tw = np.zeros(len(df))
    tw[1:] = df["sig_w"].values[:-1]
    o, c = df["open"].values, df["close"].values
    nav = np.ones(len(df))
    cur_w = 0.0
    rf_d = (1.0 + cash_rf_ann) ** (1.0 / 244.0) - 1.0
    turn = np.zeros(len(df))
    for i in range(1, len(df)):
        on_r = cur_w * (o[i] / c[i - 1] - 1.0)
        nav_o = nav[i - 1] * (1.0 + on_r)
        dw = abs(tw[i] - cur_w)
        turn[i] = dw
        nav_a = nav_o * (1.0 - dw * (fee_rt / 2.0))
        cur_w = tw[i]
        id_r = cur_w * (c[i] / o[i] - 1.0) + (1.0 - cur_w) * rf_d
        nav[i] = nav_a * (1.0 + id_r)
    df["nav"] = nav
    df["w"] = tw
    df["turn"] = turn
    return df


def apply_hysteresis(b: np.ndarray, b_ma: np.ndarray, hi_thr: float = 0.80,
                     band: float = 0.0, min_hold: int = 1) -> np.ndarray:
    """Stateful hysteresis on b > b_ma OR b > hi_thr: avoids rapid flips around the MA line."""
    n = len(b)
    out = np.zeros(n)
    state = 0
    hold = 0
    for i in range(n):
        if not (np.isfinite(b[i]) and np.isfinite(b_ma[i])):
            state = 0
            hold = 0
            continue
        if b[i] > hi_thr:
            if state == 0:
                state = 1
                hold = 1
            else:
                hold += 1
        elif state == 0:
            if b[i] > b_ma[i] + band:
                state = 1
                hold = 1
        else:
            if hold >= min_hold and b[i] < b_ma[i] - band:
                state = 0
                hold = 0
            else:
                hold += 1
        out[i] = float(state)
    return out


def period_summary(df: pd.DataFrame, nav_col="nav", w_col="w", turn_col="turn") -> dict:
    res = {}
    for pname, s_dt, e_dt in [
        ("TR09_16", "2009-01-01", "2016-12-31"),
        ("O17_26", "2017-01-01", "2026-12-25"),
        ("O21_26", "2021-01-01", "2026-12-25"),
        ("FULL", "2009-01-01", "2026-12-25"),
    ]:
        sub = df[(df["date"] >= s_dt) & (df["date"] <= e_dt)]
        if len(sub) < 100:
            res[pname] = None
            continue
        m = E1.nav_metrics(sub["date"], sub[nav_col].values, sub[w_col].values)
        if turn_col in sub.columns:
            m["turn"] = float(sub[turn_col].sum() / (len(sub) / 244.0))
        res[pname] = m
    return res


def load_real_etf_adjusted(mkt_str: str, code: str) -> pd.DataFrame:
    """Load real ETF parquet and auto-detect/adjust pure share splits (where open/prev_close jumps >25% vs index)."""
    fp = KDATA_DAY / mkt_str / f"{code}.parquet"
    df = pd.read_parquet(fp, columns=["datetime", "open", "high", "low", "close"]).rename(columns={"datetime": "date"})
    df["date"] = pd.to_datetime(df["date"]).dt.normalize()
    df = df.sort_values("date").drop_duplicates("date").reset_index(drop=True)
    # Detect overnight split jump: |open[i]/close[i-1] - 1| > 0.25 (impossible for broad A-share ETF under 10%/20% limit!)
    ratio = df["open"].values[1:] / df["close"].values[:-1]
    split_idx = np.where((ratio < 0.75) | (ratio > 1.25))[0] + 1
    if len(split_idx) > 0:
        # Backward adjust pre-split bars by exact split ratio (open[i]/close[i-1])
        # Better: use round ratio if near 0.4, 0.5, 2.0, 2.5, etc., else exact open/prev_close
        for si in split_idx:
            r_raw = df["open"].iloc[si] / df["close"].iloc[si - 1]
            # Snap to common ETF split ratios if within 2%
            r_adj = r_raw
            for cand in [0.25, 0.3333333, 0.4, 0.5, 2.0, 2.5, 3.0, 4.0]:
                if abs(r_raw / cand - 1.0) < 0.03:
                    r_adj = cand
                    break
            print(f"  [ETF Split Adj] {mkt_str}{code} on {str(df['date'].iloc[si])[:10]}: raw_ratio={r_raw:.4f} -> adj={r_adj:.4f}")
            for col in ["open", "high", "low", "close"]:
                df.loc[:si - 1, col] *= r_adj
    return df


_CLOSE_MAPS_CACHE: dict[str, dict] = {}


def get_close_maps(syms: list[str]) -> dict[str, dict]:
    for sym in syms:
        if sym not in _CLOSE_MAPS_CACHE:
            df = LD.load_qfq_df(sym, min_bars=50)
            if df is not None:
                d_arr = pd.to_datetime(df["date"]).dt.normalize().values
                _CLOSE_MAPS_CACHE[sym] = dict(zip(d_arr, df["close"].values.astype(float)))
            else:
                _CLOSE_MAPS_CACHE[sym] = {}
    return _CLOSE_MAPS_CACHE


def sim_stock_sleeve(signals_csv: Path, mkt: pd.DataFrame, stock_sec: dict,
                     cap: int = 5, risk_map: dict | None = None,
                     max_per_sector: int = 99, max_trough: int = 99,
                     plat_min_breadth: float = -1.0,
                     initial: float = 300_000.0, fee_side: float = 0.0015,
                     start_dt: str = "2009-01-05", end_dt: str = "2026-12-17") -> tuple[pd.DataFrame, pd.DataFrame]:
    """Faithful daily MTM stock sleeve simulator matching systematic.py rules using local kdata + cached qfq.
    Uses exact pre-validated buy_date, entry, stop, exit_date, exit_price from executable_signals.csv / trailing_signals_*.csv.
    """
    if risk_map is None:
        risk_map = {"平台": 0.01, "VCP": 0.01, "trough": 0.01}
    ex = pd.read_csv(signals_csv, parse_dates=["signal_date", "buy_date", "exit_date"])
    # Standardize column names across executable_signals.csv and trailing_signals_time20.csv
    if "skip_reason" in ex.columns:
        ex = ex[ex["skip_reason"].fillna("") == ""].copy()
    ex["signal_date"] = pd.to_datetime(ex["signal_date"]).dt.normalize()
    ex["buy_date"] = pd.to_datetime(ex["buy_date"]).dt.normalize()
    ex["exit_date"] = pd.to_datetime(ex["exit_date"]).dt.normalize()
    ex = ex.merge(mkt[["date", "breadth60"]].rename(columns={"date": "signal_date"}), on="signal_date", how="left")
    ex["sector"] = ex["sym"].map(stock_sec).fillna("UNKNOWN")
    ex = ex.sort_values(["buy_date", "signal_date", "sym", "form"], kind="mergesort").reset_index(drop=True)

    # Cached daily close prices for all involved symbols for true daily MTM valuation
    close_maps = get_close_maps(ex["sym"].unique().tolist())

    cal = mkt[(mkt["date"] >= start_dt) & (mkt["date"] <= end_dt)]["date"].values
    by_buy = {}
    for row in ex.itertuples():
        by_buy.setdefault(np.datetime64(row.buy_date), []).append(row)

    cash = float(initial)
    prev_nav = float(initial)
    active = []  # dicts
    ledger_rows = []
    daily_rows = []

    for dt in cal:
        # 1) Buy at open using prev_nav (same-day exit proceeds not yet available)
        for s in by_buy.get(dt, []):
            if s.form == "平台" and pd.notna(s.breadth60) and s.breadth60 < plat_min_breadth:
                continue
            if len(active) >= cap:
                continue
            if any(p["sym"] == s.sym for p in active):
                continue
            if s.sector != "UNKNOWN" and sum(1 for p in active if p["sec"] == s.sector) >= max_per_sector:
                continue
            if s.form == "trough" and sum(1 for p in active if p["form"] == "trough") >= max_trough:
                continue

            entry = float(s.entry)
            stop = float(s.stop)
            if not (np.isfinite(entry) and np.isfinite(stop) and entry > stop > 0):
                continue
            rk = risk_map.get(s.form, 0.01)
            risk_amt = prev_nav * rk
            shares = int(np.floor((risk_amt / (entry - stop)) / 100.0) * 100)
            if shares < 100:
                continue
            # Cash constraint
            max_shares = int(np.floor((cash / (entry * (1.0 + fee_side))) / 100.0) * 100)
            shares = min(shares, max_shares)
            if shares < 100:
                continue
            notional = shares * entry
            fee = notional * fee_side
            cash -= (notional + fee)
            # Scale factor between local qfq and executable_signals.csv entry price (pure ratio anchor!)
            cmap = close_maps.get(s.sym, {})
            loc_c0 = cmap.get(dt)
            active.append(dict(
                sym=s.sym, form=s.form, sec=s.sector, buy_date=dt,
                exit_date=np.datetime64(s.exit_date),
                entry=entry, stop=stop, exit_price=float(s.exit_price),
                shares=shares, buy_notional=notional, buy_fee=fee,
                scale=(entry / loc_c0) if (loc_c0 and loc_c0 > 0) else 1.0,
                last_price=entry,
            ))

        # 2) Sell positions whose exit_date <= dt
        still = []
        for p in active:
            if dt >= p["exit_date"]:
                sell_notional = p["shares"] * p["exit_price"]
                sell_fee = sell_notional * fee_side
                cash += (sell_notional - sell_fee)
                pnl = sell_notional - sell_fee - p["buy_notional"] - p["buy_fee"]
                r_net = pnl / (p["shares"] * (p["entry"] - p["stop"]))
                ledger_rows.append(dict(
                    sym=p["sym"], form=p["form"], sec=p["sec"],
                    buy_date=pd.Timestamp(p["buy_date"]), exit_date=pd.Timestamp(p["exit_date"]),
                    buy_notional=p["buy_notional"], pnl=pnl, r_net=r_net,
                ))
            else:
                still.append(p)
        active = still

        # 3) Mark active positions to daily close
        mv = 0.0
        for p in active:
            cmap = close_maps.get(p["sym"], {})
            lc = cmap.get(dt)
            if lc is not None and np.isfinite(lc) and lc > 0:
                # Reconstruct exact MTM price on same qfq basis as entry
                # Wait: better to ratio from buy_date close? Use entry/buy_open?
                # We have buy_date open in local kdata, or ratio from entry: approximate via close/close0 * entry
                # Note: small buy-day intraday diff cancels cleanly on exit_date!
                p["last_price"] = lc * p["scale"]
            mv += p["shares"] * p["last_price"]

        nav = cash + mv
        prev_nav = nav
        daily_rows.append(dict(date=pd.Timestamp(dt), nav=nav, exposure=mv / max(nav, 1e-9), n_pos=len(active)))

    return pd.DataFrame(daily_rows), pd.DataFrame(ledger_rows)


def main():
    pd.set_option("display.width", 260)
    pd.set_option("display.max_columns", 25)
    mkt = K1.build_macro_features()
    indices = K1.load_clean_indices()

    # =========================================================================
    # PART 1: Breadth Expansion Parameter Smoothness & Multi-Horizon Ensemble
    # =========================================================================
    print("=" * 95)
    print("PART 1: 宽度扩张择时 参数平滑性 + 多周期集成 + 迟滞防磨损 (ZZ500全期 & ZZ1000/GZ2000 10年OOS)")
    print("=" * 95)
    b = mkt["breadth60"].values
    dates_cal = mkt["date"]

    # Build clean candidate signal series (all low-DOF, monotonic, zero magic holes!)
    sig_map = {}
    for N in [5, 7, 10, 12, 15, 20]:
        bma = mkt["breadth60"].rolling(N).mean().values
        sig_map[f"单周期 b>MA{N} OR b>0.80"] = apply_hysteresis(b, bma, hi_thr=0.80, band=0.0, min_hold=1)
    # Threshold neighborhood around 0.80
    bma10 = mkt["breadth60"].rolling(10).mean().values
    for thr in [0.75, 0.80, 0.85, 0.90]:
        sig_map[f"阈值邻域 b>MA10 OR b>{thr:.2f}"] = apply_hysteresis(b, bma10, hi_thr=thr, band=0.0, min_hold=1)
    # Hysteresis & min_hold on MA10 (to cut turnover!)
    for band, mh in [(0.01, 1), (0.02, 1), (0.01, 3), (0.02, 3), (0.0, 3), (0.0, 5)]:
        sig_map[f"MA10迟滞 band={band:.2f} mh={mh}d"] = apply_hysteresis(b, bma10, hi_thr=0.80, band=band, min_hold=mh)
    # Multi-horizon smooth ensemble (zero single-window dependency!)
    s5 = apply_hysteresis(b, mkt["breadth60"].rolling(5).mean().values, hi_thr=0.80, band=0.01, min_hold=2)
    s10 = apply_hysteresis(b, mkt["breadth60"].rolling(10).mean().values, hi_thr=0.80, band=0.01, min_hold=2)
    s20 = apply_hysteresis(b, mkt["breadth60"].rolling(20).mean().values, hi_thr=0.80, band=0.01, min_hold=2)
    sig_map["多周期平滑(MA5+MA10+MA20等权)"] = (s5 + s10 + s20) / 3.0
    sig_map["双周期平滑(MA10+MA20等权)"] = (s10 + s20) / 2.0
    sig_map["投票2/3(MA5/10/20过半 OR b>0.8)"] = np.where((s5 + s10 + s20) >= 2.0, 1.0, 0.0)

    rows_1 = []
    for name, sw in sig_map.items():
        d500 = sim_weight_series(indices["ZZ500"], dates_cal, sw, fee_rt=0.001)
        d1000 = sim_weight_series(indices["ZZ1000"], dates_cal, sw, fee_rt=0.001)
        d2000 = sim_weight_series(indices["GZ2000"], dates_cal, sw, fee_rt=0.001)
        p5 = period_summary(d500)
        p10 = period_summary(d1000)
        p20 = period_summary(d2000)
        rows_1.append(dict(
            rule=name,
            z5_TR_cagr=p5["TR09_16"]["cagr"]*100, z5_TR_sr=p5["TR09_16"]["sharpe"],
            z5_O17_cagr=p5["O17_26"]["cagr"]*100, z5_O17_dd=p5["O17_26"]["maxdd"]*100, z5_O17_sr=p5["O17_26"]["sharpe"],
            z10_O17_cagr=p10["O17_26"]["cagr"]*100, z10_O17_dd=p10["O17_26"]["maxdd"]*100, z10_O17_sr=p10["O17_26"]["sharpe"],
            z20_O17_cagr=p20["O17_26"]["cagr"]*100, z20_O17_dd=p20["O17_26"]["maxdd"]*100, z20_O17_sr=p20["O17_26"]["sharpe"],
            z10_O21_sr=p10["O21_26"]["sharpe"],
            O17_turn=p5["O17_26"]["turn"],
        ))
    df1 = pd.DataFrame(rows_1)
    df1.to_csv(OUT / "k2_breadth_smoothness.csv", index=False)
    print(df1.round(2).to_string(index=False))

    # =========================================================================
    # PART 2: Real Tradeable ETF Verification (510300, 510500, 512100, 159915, 512890)
    # =========================================================================
    print("\n" + "=" * 95)
    print("PART 2: 真实可交易 ETF 复权校验 (510300 / 510500 / 512100 / 159915 / 512890)")
    print("=" * 95)
    etfs = {
        "510300(沪深300ETF)": load_real_etf_adjusted("SH", "510300"),
        "510500(中证500ETF)": load_real_etf_adjusted("SH", "510500"),
        "512100(中证1000ETF)": load_real_etf_adjusted("SH", "512100"),
        "159915(创业板ETF)": load_real_etf_adjusted("SZ", "159915"),
        "512890(红利低波ETF)": load_real_etf_adjusted("SH", "512890"),
    }
    sw_ens = sig_map["多周期平滑(MA5+MA10+MA20等权)"]
    sw_ma10h = sig_map["MA10迟滞 band=0.01 mh=3d"]
    sw_nonC = np.where((mkt["breadth60"].values > 0.8) | ((mkt["breadth60"].values <= 0.6) & (mkt["r20"].values > 0.05)), 1.0, 0.0)

    etf_rows = []
    for ename, edf in etfs.items():
        s_dt = "2019-02-01" if "512890" in ename else "2017-01-01"
        for rlab, sw in [("买入持有", np.ones(len(mkt))), ("多周期平滑(MA5/10/20)", sw_ens),
                         ("MA10迟滞(0.01/3d)", sw_ma10h), ("原非C门控", sw_nonC)]:
            sim_e = sim_weight_series(edf, dates_cal, sw, fee_rt=0.001, cash_rf_ann=0.0)
            sub = sim_e[sim_e["date"] >= s_dt]
            m = E1.nav_metrics(sub["date"], sub["nav"].values, sub["w"].values)
            sub21 = sim_e[sim_e["date"] >= "2021-01-01"]
            m21 = E1.nav_metrics(sub21["date"], sub21["nav"].values, sub21["w"].values)
            etf_rows.append(dict(
                etf=ename, rule=rlab, start=s_dt,
                cagr=m["cagr"]*100, dd=m["maxdd"]*100, sr=m["sharpe"], cal=m["calmar"],
                cagr21=m21["cagr"]*100, dd21=m21["maxdd"]*100, sr21=m21["sharpe"],
                expo=m["avg_expo"]*100,
            ))
    df_etf = pd.DataFrame(etf_rows)
    df_etf.to_csv(OUT / "k2_real_etf_verify.csv", index=False)
    print(df_etf.round(2).to_string(index=False))

    # =========================================================================
    # PART 3: Three-Pattern Stock Sleeve Portfolio-Layer Optimizations (Frozen Signals!)
    # =========================================================================
    print("\n" + "=" * 95)
    print("PART 3: 三形态口径二 组合风控层优化 (不改任何冻结信号定义, 逐日MTM真实30万账户)")
    print("=" * 95)
    ss = pd.read_parquet(DATA01 / "stock_sector.parquet")
    ss["sym"] = ss["market"].str.lower() + ss["code"].astype(str).str.zfill(6)
    stock_sec = dict(zip(ss["sym"], ss["sector"]))

    # Verify our baseline matches official strategy_sim_daily_300k.csv first!
    off_d = pd.read_csv(RV2 / "results" / "strategy_sim_daily_300k.csv", parse_dates=["date"]).sort_values("date")
    off_d["date"] = off_d["date"].dt.normalize()
    m_off_f = E1.nav_metrics(off_d["date"], off_d["nav"].values, off_d["exposure"].values)
    off17 = off_d[off_d["date"] >= "2017-01-01"]
    m_off_17 = E1.nav_metrics(off17["date"], off17["nav"].values, off17["exposure"].values)
    off21 = off_d[off_d["date"] >= "2021-01-01"]
    m_off_21 = E1.nav_metrics(off21["date"], off21["nav"].values, off21["exposure"].values)
    print(f"官方 30万基线校验: FULL cagr={m_off_f['cagr']*100:.2f}% dd={m_off_f['maxdd']*100:.2f}% sr={m_off_f['sharpe']:.2f} | "
          f"17-26 cagr={m_off_17['cagr']*100:.2f}% sr={m_off_17['sharpe']:.2f} | 21-26 cagr={m_off_21['cagr']*100:.2f}% sr={m_off_21['sharpe']:.2f}")

    stock_configs = [
        ("S0_复现基线(cap5,1%,无行业限)", RV2 / "results" / "executable_signals.csv", dict(cap=5, risk_map={"平台":0.01,"VCP":0.01,"trough":0.01}, max_per_sector=99, max_trough=99, plat_min_breadth=-1)),
        ("S1_+持仓同行业限1只", RV2 / "results" / "executable_signals.csv", dict(cap=5, risk_map={"平台":0.01,"VCP":0.01,"trough":0.01}, max_per_sector=1, max_trough=99, plat_min_breadth=-1)),
        ("S2_+行业限1 + trough限2仓", RV2 / "results" / "executable_signals.csv", dict(cap=5, risk_map={"平台":0.01,"VCP":0.01,"trough":0.01}, max_per_sector=1, max_trough=2, plat_min_breadth=-1)),
        ("S3_+行业限1 + trough降半风险(0.5%)", RV2 / "results" / "executable_signals.csv", dict(cap=5, risk_map={"平台":0.01,"VCP":0.01,"trough":0.005}, max_per_sector=1, max_trough=3, plat_min_breadth=-1)),
        ("S4_+行业限1 + 平台避深熊(b<0.3)", RV2 / "results" / "executable_signals.csv", dict(cap=5, risk_map={"平台":0.01,"VCP":0.01,"trough":0.01}, max_per_sector=1, max_trough=99, plat_min_breadth=0.30)),
        ("S5_影子20日时间止损(原版)", RV2 / "results" / "trailing_signals_time20.csv", dict(cap=5, risk_map={"平台":0.01,"VCP":0.01,"trough":0.01}, max_per_sector=99, max_trough=99, plat_min_breadth=-1)),
        ("S6_影子20日时间止损 + 行业限1", RV2 / "results" / "trailing_signals_time20.csv", dict(cap=5, risk_map={"平台":0.01,"VCP":0.01,"trough":0.01}, max_per_sector=1, max_trough=99, plat_min_breadth=-1)),
        ("S7_仅做平台+VCP(去trough,行业限1)", RV2 / "results" / "executable_signals.csv", dict(cap=5, risk_map={"平台":0.01,"VCP":0.01,"trough":0.0}, max_per_sector=1, max_trough=0, plat_min_breadth=-1)),
    ]

    stock_navs = {}
    rows_s = []
    for lab, csv_p, kw in stock_configs:
        ddf, ldf = sim_stock_sleeve(csv_p, mkt, stock_sec, **kw)
        stock_navs[lab] = ddf
        p = period_summary(ddf, nav_col="nav", w_col="exposure", turn_col="none")
        rows_s.append(dict(
            config=lab, trades=len(ldf),
            TR_cagr=p["TR09_16"]["cagr"]*100, TR_dd=p["TR09_16"]["maxdd"]*100, TR_sr=p["TR09_16"]["sharpe"],
            O17_cagr=p["O17_26"]["cagr"]*100, O17_dd=p["O17_26"]["maxdd"]*100, O17_sr=p["O17_26"]["sharpe"],
            O21_cagr=p["O21_26"]["cagr"]*100, O21_dd=p["O21_26"]["maxdd"]*100, O21_sr=p["O21_26"]["sharpe"],
            FULL_cagr=p["FULL"]["cagr"]*100, FULL_dd=p["FULL"]["maxdd"]*100, FULL_sr=p["FULL"]["sharpe"],
            expo=p["FULL"]["avg_expo"]*100,
        ))
    df_s = pd.DataFrame(rows_s)
    df_s.to_csv(OUT / "k2_stock_sleeve_opts.csv", index=False)
    print(df_s.round(2).to_string(index=False))

    # =========================================================================
    # PART 4: Unified Dual-Engine 口径二 Architectures & Year-by-Year Benchmark Table
    # =========================================================================
    print("\n" + "=" * 95)
    print("PART 4: 完整口径二架构正面对决 (纯ETF核心 vs 50/50双引擎 vs 闲置资金增强) — 含0%现金 & 2%货基")
    print("=" * 95)
    # Construct clean, zero-magic-hole ETF Core portfolios (using indices for full 2009-2026 history,
    # transitioning cleanly to 50/50 ZZ500+ZZ1000 once ZZ1000 exists in 2014-11, or 4-ETF dual-mom rotation!)
    # ETF Core Option A: 50% ZZ500 + 50% ZZ1000 (100% ZZ500 prior to 2014-11) gated by Multi-Horizon Smooth Breadth (MA5/10/20)
    def build_etf_core_blend(sw_arr, idx_names=("ZZ500", "ZZ1000"), fee_rt=0.001):
        cal_df = mkt[["date"]].copy()
        navs = {}
        for nm in idx_names:
            sim_i = sim_weight_series(indices[nm], dates_cal, sw_arr, fee_rt=fee_rt)
            sim_i[f"r_{nm}"] = sim_i["nav"].pct_change().fillna(0.0)
            cal_df = cal_df.merge(sim_i[["date", f"r_{nm}", "w"]].rename(columns={"w": f"w_{nm}"}), on="date", how="left")
        # Average available returns across idx_names on each day
        r_cols = [f"r_{nm}" for nm in idx_names]
        w_cols = [f"w_{nm}" for nm in idx_names]
        cal_df["ret"] = cal_df[r_cols].mean(axis=1).fillna(0.0)
        cal_df["expo"] = cal_df[w_cols].mean(axis=1).fillna(0.0)
        cal_df["nav"] = np.cumprod(1.0 + cal_df["ret"].values)
        return cal_df[["date", "nav", "ret", "expo"]]

    core_ens_500_1000 = build_etf_core_blend(sw_ens, ("ZZ500", "ZZ1000"))
    core_ma10_500_1000 = build_etf_core_blend(sw_ma10h, ("ZZ500", "ZZ1000"))
    core_ens_500_2000 = build_etf_core_blend(sw_ens, ("ZZ500", "GZ2000"))
    core_rot_ens, _ = K1.sim_dual_momentum_rotation(
        indices, mkt, ["HS300", "ZZ500", "CYB", "ZZ1000"],
        weight_fn=lambda r: 0.0,  # placeholder, we'll pass custom below
    )
    # Build rotation with sw_ens directly
    mkt_with_w = mkt.copy()
    mkt_with_w["sw_ens"] = sw_ens
    mkt_with_w["sw_ma10h"] = sw_ma10h
    core_rot_ens, _ = K1.sim_dual_momentum_rotation(
        indices, mkt_with_w, ["HS300", "ZZ500", "CYB", "ZZ1000"],
        weight_fn=lambda r: float(r.sw_ens), mom_lookback=20, top_k=2, rebal_gap_days=5, require_pos_mom=True,
    )
    core_rot_ens["ret"] = core_rot_ens["nav"].pct_change().fillna(0.0)
    core_rot_ma10, _ = K1.sim_dual_momentum_rotation(
        indices, mkt_with_w, ["HS300", "ZZ500", "CYB", "ZZ1000"],
        weight_fn=lambda r: float(r.sw_ma10h), mom_lookback=20, top_k=2, rebal_gap_days=5, require_pos_mom=True,
    )
    core_rot_ma10["ret"] = core_rot_ma10["nav"].pct_change().fillna(0.0)

    # Use official 300k daily & S1 (sector cap=1) as Stock Satellite
    sat_off = off_d[["date", "nav", "exposure"]].copy()
    sat_off["ret"] = sat_off["nav"].pct_change().fillna(0.0)
    sat_s1 = stock_navs["S1_+持仓同行业限1只"][["date", "nav", "exposure"]].copy()
    sat_s1["ret"] = sat_s1["nav"].pct_change().fillna(0.0)

    # Also build Defensive Dividend Rotation? Wait: check 2019-2026 later; keep full 2009-2026 clean first!
    def combine_port(name, df_core, df_sat, mode="50_50", rf_ann=0.0):
        mg = df_core[["date", "ret", "expo"]].rename(columns={"ret": "r_c", "expo": "e_c"}).merge(
            df_sat[["date", "ret", "exposure"]].rename(columns={"ret": "r_s", "exposure": "e_s"}),
            on="date", how="inner"
        ).sort_values("date").reset_index(drop=True)
        rf_d = (1.0 + rf_ann) ** (1.0 / 244.0) - 1.0
        if mode == "core_only":
            r = mg["r_c"].values + (1.0 - mg["e_c"].values) * rf_d
            e = mg["e_c"].values
        elif mode == "sat_only":
            r = mg["r_s"].values + (1.0 - mg["e_s"].values) * rf_d
            e = mg["e_s"].values
        elif mode == "50_50":
            e = 0.5 * mg["e_c"].values + 0.5 * mg["e_s"].values
            r = 0.5 * mg["r_c"].values + 0.5 * mg["r_s"].values + (1.0 - e) * rf_d
        elif mode == "60_40":
            e = 0.6 * mg["e_c"].values + 0.4 * mg["e_s"].values
            r = 0.6 * mg["r_c"].values + 0.4 * mg["r_s"].values + (1.0 - e) * rf_d
        elif mode == "overlay":
            # Satellite keeps full stock allocation; idle cash (1 - e_s_lag) invests in Core ETF!
            # Since r_c already reflects e_c exposure, idle * r_c invests idle cash at core weight e_c!
            idle = np.clip(1.0 - mg["e_s"].shift(1).fillna(0.0).values, 0.0, 1.0)
            e = mg["e_s"].values + idle * mg["e_c"].values
            r = mg["r_s"].values + idle * mg["r_c"].values + np.clip(1.0 - e, 0.0, 1.0) * rf_d
        mg["nav"] = np.cumprod(1.0 + r)
        mg["w"] = e
        mg["turn"] = 0.0
        corr = float(mg["r_c"].corr(mg["r_s"]))
        return mg, corr

    arch_specs = [
        ("基准: 沪深300 买入持有", sim_weight_series(indices["HS300"], dates_cal, np.ones(len(mkt)), 0.0), sat_off, "core_only", 0.0),
        ("基准: 中证500 买入持有", sim_weight_series(indices["ZZ500"], dates_cal, np.ones(len(mkt)), 0.0), sat_off, "core_only", 0.0),
        ("A0_原三形态30万(官方基线, 0%现金)", core_ens_500_1000, sat_off, "sat_only", 0.0),
        ("A1_纯ETF核心: 500+1000 多周期平滑(MA5/10/20)", core_ens_500_1000, sat_off, "core_only", 0.0),
        ("A2_纯ETF核心: 500+1000 MA10迟滞(0.01/3d)", core_ma10_500_1000, sat_off, "core_only", 0.0),
        ("A3_纯ETF核心: 4宽基轮动Top2 + 多周期平滑", core_rot_ens, sat_off, "core_only", 0.0),
        ("A4_纯ETF核心: 4宽基轮动Top2 + MA10迟滞", core_rot_ma10, sat_off, "core_only", 0.0),
        ("B1_50/50双引擎: [500+1000平滑] + [三形态行业限1]", core_ens_500_1000, sat_s1, "50_50", 0.0),
        ("B2_50/50双引擎: [500+1000 MA10] + [三形态行业限1]", core_ma10_500_1000, sat_s1, "50_50", 0.0),
        ("B3_50/50双引擎: [4宽基轮动平滑] + [三形态行业限1]", core_rot_ens, sat_s1, "50_50", 0.0),
        ("B4_60/40双引擎: [500+1000平滑] + [三形态官方]", core_ens_500_1000, sat_off, "60_40", 0.0),
        ("C1_闲钱增强: 三形态行业限1 + 闲钱[500+1000平滑]", core_ens_500_1000, sat_s1, "overlay", 0.0),
        ("C2_闲钱增强: 三形态行业限1 + 闲钱[500+1000 MA10]", core_ma10_500_1000, sat_s1, "overlay", 0.0),
        ("C3_闲钱增强: 三形态行业限1 + 闲钱[4宽基轮动平滑]", core_rot_ens, sat_s1, "overlay", 0.0),
        ("B1_含2%货基: [500+1000平滑] + [三形态行业限1]", core_ens_500_1000, sat_s1, "50_50", 0.02),
        ("A1_含2%货基: 纯ETF[500+1000平滑]", core_ens_500_1000, sat_off, "core_only", 0.02),
    ]

    arch_dfs = {}
    rows_4 = []
    for name, dfc, dfs, mode, rf in arch_specs:
        if "ret" not in dfc.columns:
            dfc = dfc.copy()
            dfc["ret"] = dfc["nav"].pct_change().fillna(0.0)
            dfc["expo"] = dfc["w"]
        mg, corr = combine_port(name, dfc, dfs, mode=mode, rf_ann=rf)
        arch_dfs[name] = mg
        p = period_summary(mg, nav_col="nav", w_col="w")
        rows_4.append(dict(
            arch=name, corr=corr,
            TR_cagr=p["TR09_16"]["cagr"]*100, TR_dd=p["TR09_16"]["maxdd"]*100, TR_sr=p["TR09_16"]["sharpe"],
            O17_cagr=p["O17_26"]["cagr"]*100, O17_dd=p["O17_26"]["maxdd"]*100, O17_sr=p["O17_26"]["sharpe"],
            O21_cagr=p["O21_26"]["cagr"]*100, O21_dd=p["O21_26"]["maxdd"]*100, O21_sr=p["O21_26"]["sharpe"],
            FULL_cagr=p["FULL"]["cagr"]*100, FULL_dd=p["FULL"]["maxdd"]*100, FULL_sr=p["FULL"]["sharpe"],
            expo=p["O17_26"]["avg_expo"]*100,
        ))
    df4 = pd.DataFrame(rows_4)
    df4.to_csv(OUT / "k2_architectures_summary.csv", index=False)
    print(df4.round(2).to_string(index=False))

    # Year-by-year table (2009..2026) for key strategies vs HS300 & ZZ500!
    print("\n" + "=" * 95)
    print("PART 5: 分年收益表 (2009-2026, %, 0%现金利率口径)")
    print("=" * 95)
    show_keys = [
        ("HS300", "基准: 沪深300 买入持有"),
        ("ZZ500", "基准: 中证500 买入持有"),
        ("三形态原版", "A0_原三形态30万(官方基线, 0%现金)"),
        ("纯ETF平滑", "A1_纯ETF核心: 500+1000 多周期平滑(MA5/10/20)"),
        ("纯ETF_MA10", "A2_纯ETF核心: 500+1000 MA10迟滞(0.01/3d)"),
        ("50/50双引擎", "B1_50/50双引擎: [500+1000平滑] + [三形态行业限1]"),
        ("闲钱增强", "C1_闲钱增强: 三形态行业限1 + 闲钱[500+1000平滑]"),
    ]
    y_rows = []
    for y in range(2009, 2027):
        row = dict(year=y)
        for short, full_k in show_keys:
            dfx = arch_dfs[full_k]
            sub = dfx[dfx["date"].dt.year == y]
            pre = dfx[dfx["date"].dt.year < y]
            if len(sub) == 0:
                row[short] = np.nan
            else:
                v0 = pre["nav"].iloc[-1] if len(pre) else sub["nav"].iloc[0]
                row[short] = (sub["nav"].iloc[-1] / v0 - 1.0) * 100
        y_rows.append(row)
    df_y = pd.DataFrame(y_rows)
    df_y.to_csv(OUT / "k2_yearly_returns.csv", index=False)
    print(df_y.round(1).to_string(index=False))
    # Win rate vs HS300 & ZZ500 & positive years (2017-2026 OOS)
    y17 = df_y[df_y["year"] >= 2017]
    print("\n[2017-2026 10年OOS 年度胜率统计]:")
    for short, _ in show_keys[2:]:
        pos = (y17[short] > 0).sum()
        beat300 = (y17[short] > y17["HS300"]).sum()
        beat500 = (y17[short] > y17["ZZ500"]).sum()
        worst = y17[short].min()
        print(f"  {short:10s}: 正收益 {pos}/10年, 跑赢沪深300 {beat300}/10年, 跑赢中证500 {beat500}/10年, 最差年份 {worst:+.1f}%")


if __name__ == "__main__":
    main()
