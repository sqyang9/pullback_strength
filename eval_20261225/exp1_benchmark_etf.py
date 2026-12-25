#!/usr/bin/env python3
"""Exp 1: Beta vs Alpha & Environment-Gated ETF / Index / Same-Sector Benchmark Analysis.

Covers both:
  (A) Platform Stand-Follow (platform_stand_follow_20261225, 9,790 trades)
      - Trade-level decomposition: Stock vs Sector vs Market (Equal-Weight, CSI300/500/1000, GZ2000, ChiNext)
      - Account-level head-to-head: Env-gated Index/ETF vs Stand-Follow Stock Portfolio
  (B) Three-Pattern System (research-v2: Platform / VCP / Trough, 1,004 executable trades + 300k daily NAV)
      - Trade-level excess return vs Same-Sector index & Market indices (fulfilling README thesis)
      - Account-level exposure-matched ETF counterfactual (same daily exposure invested in index/ETF)
"""
from __future__ import annotations

import os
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


def load_index(mkt: str, code: str) -> pd.DataFrame:
    fp = KDATA_DAY / mkt / f"{code}.parquet"
    df = pd.read_parquet(fp, columns=["datetime", "open", "high", "low", "close"])
    df = df.rename(columns={"datetime": "date"})
    df["date"] = pd.to_datetime(df["date"]).dt.normalize()
    df = df.sort_values("date").drop_duplicates("date").reset_index(drop=True)
    return df


def load_market() -> pd.DataFrame:
    m = pd.read_csv(LD.latest_market_csv(), parse_dates=["date"]).sort_values("date").reset_index(drop=True)
    m["date"] = m["date"].dt.normalize()
    m["mkt_ret20_pre"] = m["idx"] / m["idx"].shift(20) - 1.0

    def tier(r):
        if pd.isna(r.breadth60):
            return "C"
        if r.breadth60 > 0.9 or (r.breadth60 > 0.8 and pd.notna(r.mkt_ret20_pre) and r.mkt_ret20_pre > 0.10):
            return "S"
        if r.breadth60 > 0.8:
            return "A"
        if r.breadth60 <= 0.6 and pd.notna(r.mkt_ret20_pre) and r.mkt_ret20_pre > 0.05:
            return "B"
        return "C"

    m["env"] = m.apply(tier, axis=1)
    return m


def sim_stand_follow_baseline():
    """Reproduce exact platform_stable_expectancy.py baseline trades + exit dates."""
    z = np.load(PSF / "platform_forward20_paths.npz")
    P, H, L = z["P"], z["H"], z["L"]
    meta = pd.read_csv(PSF / "platform_forward20_meta.csv", parse_dates=["entry_date"])
    q = pd.read_csv(PSF / "platform_ta_trades.csv", parse_dates=["entry_date", "date"])
    j = meta.merge(q.drop(columns=["breadth60", "year"]), on=["sym", "entry_date"], how="left")
    assert len(j) == len(meta)
    pivot_ret = -j["entry_width"].values
    Runit = j["entry_width"].values
    FEE = 0.003

    n = len(P)
    ret = P[:, -1].copy()
    day = np.full(n, 19)
    kind = np.array(["到期20日"] * n, dtype=object)
    alive = np.ones(n, bool)
    mfe = np.maximum.accumulate(H, axis=1)
    for d in range(1, 20):
        hit = alive & (L[:, d] <= -0.08)
        ret[hit] = -0.08
        day[hit] = d
        kind[hit] = "价格止损"
        alive &= ~hit
        if d == 19:
            break
        ex = [
            ("结构止损", alive & (P[:, d] <= pivot_ret)),
        ]
        if d <= 5:
            ex.append(("逻辑止损", alive & (P[:, d] < -0.02) & (P[:, d - 1] < -0.02) & (mfe[:, d] < 0.03)))
        t = np.zeros(n, bool)
        if d == 4:
            t = (P[:, d] <= 0) & (mfe[:, d] < 0.03)
        if d == 9:
            t = (P[:, d] < 0.02) & (mfe[:, d] < 0.05)
        ex.append(("时间止损", alive & t))
        for name, mask in ex:
            mask = mask & alive
            ret[mask] = P[mask, d]
            day[mask] = d
            kind[mask] = name
            alive &= ~mask

    j["gross_4exit"] = ret
    j["net_4exit"] = ret - FEE
    j["hold_4exit"] = day + 1
    j["kind_4exit"] = kind
    j["R_4exit"] = (ret - FEE) / Runit
    j["gross_20d"] = P[:, -1]
    j["net_20d"] = P[:, -1] - FEE
    j["wave"] = (
        (j["year"] == 2015)
        | ((j["entry_date"] >= "2019-02-01") & (j["entry_date"] <= "2019-04-30"))
        | ((j["entry_date"] >= "2024-09-01") & (j["entry_date"] <= "2024-11-30"))
    )
    return j


def compute_index_forward_returns(idx_df: pd.DataFrame, dates: pd.Series, holds: np.ndarray, use_open_entry=True) -> np.ndarray:
    """Compute index return from entry_date open (or prev close) to entry_date + (hold-1) trading days close."""
    d_arr = idx_df["date"].values
    o_arr = idx_df["open"].values
    c_arr = idx_df["close"].values
    date_to_pos = {d: i for i, d in enumerate(d_arr)}
    out = np.full(len(dates), np.nan)
    for k, (dt, h) in enumerate(zip(dates.values, holds)):
        p = date_to_pos.get(dt)
        if p is None:
            continue
        ep = p + int(h) - 1
        if ep >= len(c_arr):
            continue
        p0 = o_arr[p] if (use_open_entry and o_arr[p] > 0) else c_arr[p]
        if p0 > 0:
            out[k] = c_arr[ep] / p0 - 1.0
    return out


def compute_date_range_returns(idx_df: pd.DataFrame, buy_dates: pd.Series, exit_dates: pd.Series, use_open_entry=True) -> np.ndarray:
    """Compute index return from buy_date open to exit_date close."""
    d_arr = idx_df["date"].values
    o_arr = idx_df["open"].values
    c_arr = idx_df["close"].values
    date_to_pos = {d: i for i, d in enumerate(d_arr)}
    out = np.full(len(buy_dates), np.nan)
    for k, (bd, ed) in enumerate(zip(buy_dates.values, exit_dates.values)):
        p0_idx = date_to_pos.get(bd)
        p1_idx = date_to_pos.get(ed)
        if p0_idx is None or p1_idx is None or p1_idx < p0_idx:
            continue
        p0 = o_arr[p0_idx] if (use_open_entry and o_arr[p0_idx] > 0) else c_arr[p0_idx]
        if p0 > 0:
            out[k] = c_arr[p1_idx] / p0 - 1.0
    return out


def compute_sector_returns_by_hold(sec_idx: pd.DataFrame, stock_sec: dict, syms: pd.Series, entry_dates: pd.Series, holds: np.ndarray) -> np.ndarray:
    """Exact same-sector index return from entry_date open to entry_date + (hold-1) trading days close."""
    sec_maps = {}
    for sec, g in sec_idx.groupby("sector"):
        g = g.sort_values("date")
        d_arr = g["date"].values
        o_arr = g["open"].values
        c_arr = g["close"].values
        sec_maps[sec] = ({d: i for i, d in enumerate(d_arr)}, o_arr, c_arr)

    out = np.full(len(syms), np.nan)
    for k, (sym, dt, h) in enumerate(zip(syms.values, entry_dates.values, holds)):
        sec = stock_sec.get(sym)
        if sec is None or sec not in sec_maps:
            continue
        pos_map, o_arr, c_arr = sec_maps[sec]
        p = pos_map.get(dt)
        if p is None:
            continue
        ep = p + int(h) - 1
        if ep >= len(c_arr):
            continue
        p0 = o_arr[p] if o_arr[p] > 0 else c_arr[p]
        if p0 > 0:
            out[k] = c_arr[ep] / p0 - 1.0
    return out


def compute_sector_returns_by_dates(sec_idx: pd.DataFrame, stock_sec: dict, syms: pd.Series, buy_dates: pd.Series, exit_dates: pd.Series) -> np.ndarray:
    sec_maps = {}
    for sec, g in sec_idx.groupby("sector"):
        g = g.sort_values("date")
        d_arr = g["date"].values
        o_arr = g["open"].values
        c_arr = g["close"].values
        sec_maps[sec] = ({d: i for i, d in enumerate(d_arr)}, o_arr, c_arr)

    out = np.full(len(syms), np.nan)
    for k, (sym, bd, ed) in enumerate(zip(syms.values, buy_dates.values, exit_dates.values)):
        sec = stock_sec.get(sym)
        if sec is None or sec not in sec_maps:
            continue
        pos_map, o_arr, c_arr = sec_maps[sec]
        p0_idx = pos_map.get(bd)
        p1_idx = pos_map.get(ed)
        if p0_idx is None or p1_idx is None or p1_idx < p0_idx:
            continue
        p0 = o_arr[p0_idx] if o_arr[p0_idx] > 0 else c_arr[p0_idx]
        if p0 > 0:
            out[k] = c_arr[p1_idx] / p0 - 1.0
    return out


def nav_metrics(dates: pd.Series, nav: np.ndarray, expo: np.ndarray | None = None) -> dict:
    s = pd.Series(nav, index=pd.to_datetime(dates))
    rets = s.pct_change().dropna()
    yrs = (s.index[-1] - s.index[0]).days / 365.25
    cagr = (s.iloc[-1] / s.iloc[0]) ** (1.0 / yrs) - 1.0 if yrs > 0 else np.nan
    dd = (s / s.cummax() - 1.0).min()
    ann_vol = rets.std() * np.sqrt(244)
    sharpe = (rets.mean() * 244) / ann_vol if ann_vol > 0 else np.nan
    calmar = cagr / abs(dd) if dd < 0 else np.nan
    res = dict(
        start=str(s.index[0])[:10],
        end=str(s.index[-1])[:10],
        final=float(s.iloc[-1] / s.iloc[0]),
        cagr=float(cagr),
        maxdd=float(dd),
        ann_vol=float(ann_vol),
        sharpe=float(sharpe),
        calmar=float(calmar),
    )
    if expo is not None:
        res["avg_expo"] = float(np.mean(expo))
        res["active_day_pct"] = float(np.mean(expo > 0))
    return res


def sim_env_gated_index(idx_df: pd.DataFrame, mkt: pd.DataFrame, weight_fn, fee_rt=0.001, start_date="2009-01-01", end_date="2026-12-25") -> tuple[dict, pd.DataFrame]:
    """T-day close decides env -> T+1 open sets target weight in index.
    Daily MTM NAV tracks exact open-to-close + overnight returns with transaction cost on weight changes.
    """
    df = idx_df.merge(mkt[["date", "breadth60", "mkt_ret20_pre", "env"]], on="date", how="inner")
    df = df[(df["date"] >= start_date) & (df["date"] <= end_date)].sort_values("date").reset_index(drop=True)
    # T-day signal determines target weight executed at T+1 open
    sig_w = df.apply(weight_fn, axis=1).values
    target_w = np.zeros(len(df))
    target_w[1:] = sig_w[:-1]  # shift 1 day: T close -> T+1 open

    nav = np.ones(len(df))
    expo = np.zeros(len(df))
    cur_w = 0.0
    o = df["open"].values
    c = df["close"].values
    for i in range(1, len(df)):
        # Overnight return on existing position (from prev close to today open)
        overnight = o[i] / c[i - 1] - 1.0
        nav_open = nav[i - 1] * (1.0 + cur_w * overnight)
        # Rebalance at today open to target_w[i]
        dw = abs(target_w[i] - cur_w)
        cost = dw * (fee_rt / 2.0)  # half round-trip per one-way turnover
        nav_after_rebal = nav_open * (1.0 - cost)
        cur_w = target_w[i]
        # Intraday return from today open to today close
        intraday = c[i] / o[i] - 1.0
        nav[i] = nav_after_rebal * (1.0 + cur_w * intraday)
        expo[i] = cur_w

    df["nav"] = nav
    df["expo"] = expo
    # Also compute ex-3-waves return (zeroing daily return during 2015, 2019-02..04, 2024-09..11)
    wave = (
        (df["date"].dt.year == 2015)
        | ((df["date"] >= "2019-02-01") & (df["date"] <= "2019-04-30"))
        | ((df["date"] >= "2024-09-01") & (df["date"] <= "2024-11-30"))
    ).values
    dret = pd.Series(nav).pct_change().fillna(0.0).values
    ex_nav = np.cumprod(1.0 + np.where(wave, 0.0, dret))
    m = nav_metrics(df["date"], nav, expo)
    m["ex_wave_final"] = float(ex_nav[-1])
    yrs_ex = (~wave).sum() / 244.0
    m["ex_wave_cagr"] = float(ex_nav[-1] ** (1.0 / yrs_ex) - 1.0) if yrs_ex > 0 else np.nan
    return m, df


def main():
    mkt = load_market()
    mkt_as_idx = pd.DataFrame({
        "date": mkt["date"],
        "open": mkt["idx"].shift(1).fillna(mkt["idx"]),  # EW index only has close; prev close is conservative proxy for T+1 open
        "close": mkt["idx"],
    })
    indices = {
        "全A等权": mkt_as_idx,
        "沪深300": load_index("SH", "000300"),
        "中证500": load_index("SH", "000905"),
        "中证1000": load_index("SH", "000852"),
        "国证2000": load_index("SZ", "399303"),
        "创业板指": load_index("SZ", "399006"),
    }
    ss = pd.read_parquet(DATA01 / "stock_sector.parquet")
    ss["sym"] = ss["market"].str.lower() + ss["code"].astype(str).str.zfill(6)
    stock_sec = dict(zip(ss["sym"], ss["sector"]))
    sec_idx = pd.read_parquet(DATA01 / "sector_index.parquet", columns=["date", "open", "close", "sector"])
    sec_idx["date"] = pd.to_datetime(sec_idx["date"]).dt.normalize()

    # =========================================================================
    # PART A: Stand-Follow Trade-Level Beta vs Sector vs Alpha Decomposition
    # =========================================================================
    print("=" * 90)
    print("PART A: 站稳跟随 (9,790笔) 收益拆解: 股票 vs 同行业板块 vs 宽基指数")
    print("=" * 90)
    j = sim_stand_follow_baseline()

    # Compute 20-day and matched 4-exit holding benchmark returns
    hold20 = np.full(len(j), 20, dtype=int)
    hold4 = j["hold_4exit"].values.astype(int)
    for name, idf in indices.items():
        use_open = (name != "全A等权")
        j[f"bm20_{name}"] = compute_index_forward_returns(idf, j["entry_date"], hold20, use_open_entry=use_open)
        j[f"bm4_{name}"] = compute_index_forward_returns(idf, j["entry_date"], hold4, use_open_entry=use_open)
    j["bm20_同行业"] = compute_sector_returns_by_hold(sec_idx, stock_sec, j["sym"], j["entry_date"], hold20)
    j["bm4_同行业"] = compute_sector_returns_by_hold(sec_idx, stock_sec, j["sym"], j["entry_date"], hold4)

    gates = {
        "全池v2": np.ones(len(j), bool),
        "S级": (j["env"] == "S").values,
        "A级": (j["env"] == "A").values,
        "B级": (j["env"] == "B").values,
        "breadth>0.8(S+A)": (j["breadth60"] > 0.8).values,
        "非C(S+A+B)": (j["env"] != "C").values,
        "C级": (j["env"] == "C").values,
        "非C·剔三波": ((j["env"] != "C") & (~j["wave"])).values,
        "非C·2017后": ((j["env"] != "C") & (j["year"] >= 2017)).values,
    }

    rows_a = []
    for gl, mask in gates.items():
        d = j[mask]
        row = dict(
            gate=gl, n=len(d), days=int(d["entry_date"].nunique()),
            stk_20d=d["gross_20d"].mean(),
            ew_20d=d["mkt_fwd20"].mean(),
            ex_ew_20d=(d["gross_20d"] - d["mkt_fwd20"]).mean(),
            ex_ew_20d_dayeq=d.groupby("entry_date").apply(lambda g: (g["gross_20d"] - g["mkt_fwd20"]).mean(), include_groups=False).mean(),
            sec_20d=d["bm20_同行业"].mean(),
            ex_sec_20d=(d["gross_20d"] - d["bm20_同行业"]).mean(),
            sec_over_ew_20d=(d["bm20_同行业"] - d["mkt_fwd20"]).mean(),
            ex_csi500_20d=(d["gross_20d"] - d["bm20_中证500"]).mean(),
            ex_csi1000_20d=(d["gross_20d"] - d["bm20_中证1000"]).mean(),
            ex_gz2000_20d=(d["gross_20d"] - d["bm20_国证2000"]).mean(),
            # 4-exit net vs matched-hold benchmark
            stk_4exit_net=d["net_4exit"].mean(),
            ex_ew_4exit=(d["net_4exit"] - d["bm4_全A等权"]).mean(),
            ex_sec_4exit=(d["net_4exit"] - d["bm4_同行业"]).mean(),
            ex_csi1000_4exit=(d["net_4exit"] - d["bm4_中证1000"]).mean(),
            ex_gz2000_4exit=(d["net_4exit"] - d["bm4_国证2000"]).mean(),
        )
        rows_a.append(row)
    df_a = pd.DataFrame(rows_a)
    df_a.to_csv(OUT / "exp1_stand_follow_excess.csv", index=False)
    pd.set_option("display.width", 260)
    pd.set_option("display.max_columns", 30)
    cols_show1 = ["gate", "n", "stk_20d", "ew_20d", "ex_ew_20d", "ex_ew_20d_dayeq", "ex_sec_20d", "ex_csi500_20d", "ex_csi1000_20d", "ex_gz2000_20d"]
    print("\n[A1] 20日持有毛收益 vs 基准超额 (正=跑赢基准):")
    print((df_a[cols_show1].assign(**{c: df_a[c] * 100 for c in cols_show1[2:]})).round(2).to_string(index=False))
    cols_show2 = ["gate", "n", "stk_4exit_net", "ex_ew_4exit", "ex_sec_4exit", "ex_csi1000_4exit", "ex_gz2000_4exit"]
    print("\n[A2] 四种退出净收益 vs 同期持仓基准超额:")
    print((df_a[cols_show2].assign(**{c: df_a[c] * 100 for c in cols_show2[2:]})).round(2).to_string(index=False))

    # =========================================================================
    # PART B: Account-Level Environment-Gated Index/ETF vs Stand-Follow
    # =========================================================================
    print("\n" + "=" * 90)
    print("PART B: 账户层对照 —— 同环境门控买指数/ETF vs 买入持有")
    print("=" * 90)
    weight_rules = {
        "买入持有(100%)": lambda r: 1.0,
        "S级(100%)": lambda r: 1.0 if r.env == "S" else 0.0,
        "S+A(breadth>0.8, 100%)": lambda r: 1.0 if r.breadth60 > 0.8 else 0.0,
        "非C(S+A+B, 100%)": lambda r: 1.0 if r.env != "C" else 0.0,
        "非C分级(S100/AB50/C0)": lambda r: 1.0 if r.env == "S" else (0.5 if r.env in ("A", "B") else 0.0),
        "非C低仓(S40/AB20/C0, 匹配个股仓位)": lambda r: 0.40 if r.env == "S" else (0.20 if r.env in ("A", "B") else 0.0),
        "breadth>0.6(100%)": lambda r: 1.0 if r.breadth60 > 0.6 else 0.0,
    }
    rows_b = []
    # Period 1: 2009-01-01 to 2026-12-25 (full period for 300/500/EW)
    for period_name, s_dt, idx_list in [
        ("2009-2026", "2009-01-01", ["全A等权", "中证500", "沪深300"]),
        ("2015-2026", "2015-01-01", ["全A等权", "中证1000", "国证2000", "中证500", "创业板指", "沪深300"]),
        ("2017-2026", "2017-01-01", ["全A等权", "中证1000", "国证2000", "中证500", "创业板指", "沪深300"]),
    ]:
        for idx_name in idx_list:
            for rname, wfn in weight_rules.items():
                m, _ = sim_env_gated_index(indices[idx_name], mkt, wfn, fee_rt=0.001, start_date=s_dt)
                rows_b.append(dict(period=period_name, index=idx_name, rule=rname, **m))
    df_b = pd.DataFrame(rows_b)
    df_b.to_csv(OUT / "exp1_env_gated_etf.csv", index=False)

    for per in ["2009-2026", "2015-2026", "2017-2026"]:
        sub = df_b[df_b["period"] == per].copy()
        for c in ["cagr", "maxdd", "ann_vol", "avg_expo", "active_day_pct", "ex_wave_cagr"]:
            sub[c] = (sub[c] * 100).round(2)
        sub["final"] = sub["final"].round(2)
        sub["sharpe"] = sub["sharpe"].round(2)
        sub["calmar"] = sub["calmar"].round(2)
        print(f"\n[B · {per}] (ETF往返费0.10%, T日收盘判环境, T+1开盘调仓):")
        print(sub[["index", "rule", "final", "cagr", "maxdd", "sharpe", "calmar", "avg_expo", "ex_wave_cagr"]].to_string(index=False))

    # =========================================================================
    # PART C: Three-Pattern (Platform / VCP / Trough) vs Same-Sector & Market
    # =========================================================================
    print("\n" + "=" * 90)
    print("PART C: 三形态 (1,004笔可执行交易) 同期同行业板块 & 宽基超额收益检验")
    print("=" * 90)
    ex = pd.read_csv(RV2 / "results" / "executable_signals.csv", parse_dates=["signal_date", "buy_date", "exit_date"])
    ex = ex[ex["skip_reason"].fillna("") == ""].copy().reset_index(drop=True)
    ex["ret_gross"] = ex["exit_price"] / ex["entry"] - 1.0
    ex["ret_net30"] = ex["ret_gross"] - 0.003
    ex["year"] = ex["buy_date"].dt.year
    # Merge env from market.csv on signal_date
    ex = ex.merge(mkt[["date", "breadth60", "mkt_ret20_pre", "env"]].rename(columns={"date": "signal_date"}),
                  on="signal_date", how="left")

    for name, idf in indices.items():
        use_open = (name != "全A等权")
        ex[f"bm_{name}"] = compute_date_range_returns(idf, ex["buy_date"], ex["exit_date"], use_open_entry=use_open)
    ex["bm_同行业"] = compute_sector_returns_by_dates(sec_idx, stock_sec, ex["sym"], ex["buy_date"], ex["exit_date"])

    rows_c = []
    for sub_label, sub_mask in [
        ("三形态合计·全期", np.ones(len(ex), bool)),
        ("三形态合计·2017后", (ex["year"] >= 2017).values),
        ("平台·全期", (ex["form"] == "平台").values),
        ("平台·2017后", ((ex["form"] == "平台") & (ex["year"] >= 2017)).values),
        ("VCP·全期", (ex["form"] == "VCP").values),
        ("VCP·2017后", ((ex["form"] == "VCP") & (ex["year"] >= 2017)).values),
        ("trough·全期", (ex["form"] == "trough").values),
        ("trough·2017后", ((ex["form"] == "trough") & (ex["year"] >= 2017)).values),
    ]:
        d = ex[sub_mask]
        ex_sec = (d["ret_net30"] - d["bm_同行业"]).dropna()
        ex_ew = (d["ret_net30"] - d["bm_全A等权"]).dropna()
        ex_500 = (d["ret_net30"] - d["bm_中证500"]).dropna()
        ex_1000 = (d["ret_net30"] - d["bm_中证1000"]).dropna()
        # Cluster t-stat by buy_date for ex_sec and ex_ew
        def cluster_t(series, dates):
            tmp = pd.DataFrame({"v": series, "dt": dates}).dropna()
            g = tmp.groupby("dt")["v"].mean()
            if len(g) < 3 or g.std() == 0:
                return np.nan
            return float(g.mean() / (g.std() / np.sqrt(len(g))))

        rows_c.append(dict(
            group=sub_label, n=len(d), n_sec=len(ex_sec),
            stk_net=d["ret_net30"].mean(),
            sec_ret=d["bm_同行业"].mean(),
            ex_sec_mean=ex_sec.mean(),
            ex_sec_med=ex_sec.median(),
            beat_sec=(ex_sec > 0).mean(),
            t_sec_day=cluster_t(d["ret_net30"] - d["bm_同行业"], d["buy_date"]),
            ew_ret=d["bm_全A等权"].mean(),
            ex_ew_mean=ex_ew.mean(),
            ex_ew_med=ex_ew.median(),
            beat_ew=(ex_ew > 0).mean(),
            t_ew_day=cluster_t(d["ret_net30"] - d["bm_全A等权"], d["buy_date"]),
            ex_csi500=ex_500.mean(),
            ex_csi1000=ex_1000.mean() if len(ex_1000) else np.nan,
            R_net30=d["r_中性0.30%"].mean(),
        ))
    df_c = pd.DataFrame(rows_c)
    df_c.to_csv(OUT / "exp1_three_pattern_excess.csv", index=False)
    ex.to_csv(OUT / "exp1_three_pattern_trades_enriched.csv", index=False)
    show_c = df_c.copy()
    for c in ["stk_net", "sec_ret", "ex_sec_mean", "ex_sec_med", "beat_sec", "ew_ret", "ex_ew_mean", "ex_ew_med", "beat_ew", "ex_csi500", "ex_csi1000"]:
        show_c[c] = (show_c[c] * 100).round(2)
    for c in ["t_sec_day", "t_ew_day", "R_net30"]:
        show_c[c] = show_c[c].round(2)
    print(show_c[["group", "n", "R_net30", "stk_net", "sec_ret", "ex_sec_mean", "ex_sec_med", "beat_sec", "t_sec_day", "ex_ew_mean", "beat_ew", "ex_csi500", "ex_csi1000"]].to_string(index=False))

    # =========================================================================
    # PART D: Three-Pattern 300k Account vs Exposure-Matched Index/ETF Counterfactual
    # =========================================================================
    print("\n" + "=" * 90)
    print("PART D: 三形态 30万账户 vs 同期同仓位买指数/ETF 反事实对照")
    print("=" * 90)
    sim_d = pd.read_csv(RV2 / "results" / "strategy_sim_daily_300k.csv", parse_dates=["date"]).sort_values("date").reset_index(drop=True)
    rows_d = []
    for per_name, s_dt, idx_list in [
        ("2009-2026", "2009-01-01", ["全A等权", "中证500", "沪深300"]),
        ("2015-2026", "2015-01-01", ["全A等权", "中证1000", "国证2000", "中证500", "创业板指", "沪深300"]),
        ("2017-2026", "2017-01-01", ["全A等权", "中证1000", "国证2000", "中证500", "创业板指", "沪深300"]),
    ]:
        sd = sim_d[sim_d["date"] >= s_dt].copy().reset_index(drop=True)
        m_strat = nav_metrics(sd["date"], sd["nav"].values, sd["exposure"].values)
        rows_d.append(dict(period=per_name, strategy="三形态30万账户(实盘模拟)", **m_strat))
        for idx_name in idx_list:
            idf = indices[idx_name][["date", "close"]].rename(columns={"close": "idx_c"})
            mg = sd[["date", "exposure"]].merge(idf, on="date", how="inner").sort_values("date").reset_index(drop=True)
            # Yesterday's exposure earns today's index return (exact exposure-matched beta portfolio!)
            idx_ret = mg["idx_c"].pct_change().fillna(0.0).values
            lag_expo = mg["exposure"].shift(1).fillna(0.0).values
            # Also deduct small ETF rebalancing friction
            d_expo = np.abs(np.diff(mg["exposure"].values, prepend=0.0))
            port_ret = lag_expo * idx_ret - d_expo * 0.0005
            nav_cf = np.cumprod(1.0 + port_ret)
            m_cf = nav_metrics(mg["date"], nav_cf, mg["exposure"].values)
            rows_d.append(dict(period=per_name, strategy=f"同日同仓位买 {idx_name}", **m_cf))
            # Also fixed average exposure (constant-weight passive benchmark)
            avg_e = mg["exposure"].mean()
            nav_fix = np.cumprod(1.0 + avg_e * idx_ret)
            m_fix = nav_metrics(mg["date"], nav_fix, np.full(len(mg), avg_e))
            rows_d.append(dict(period=per_name, strategy=f"固定同均仓({avg_e*100:.0f}%)买 {idx_name}", **m_fix))
    df_d = pd.DataFrame(rows_d)
    df_d.to_csv(OUT / "exp1_account_counterfactual.csv", index=False)
    for per in ["2009-2026", "2015-2026", "2017-2026"]:
        sub = df_d[df_d["period"] == per].copy()
        for c in ["cagr", "maxdd", "ann_vol", "avg_expo"]:
            sub[c] = (sub[c] * 100).round(2)
        for c in ["final", "sharpe", "calmar"]:
            sub[c] = sub[c].round(2)
        print(f"\n[D · {per}]:")
        print(sub[["strategy", "final", "cagr", "maxdd", "sharpe", "calmar", "avg_expo"]].to_string(index=False))


if __name__ == "__main__":
    main()
