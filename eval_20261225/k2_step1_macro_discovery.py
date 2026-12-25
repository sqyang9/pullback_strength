#!/usr/bin/env python3
"""K2 Step 1: First-Principles Macro Breadth-Momentum Regime & Broad ETF Style Rotation.

Strict discipline:
  - Economic hypotheses formulated from A-share market microstructure (breadth level, breadth expansion/slope,
    short-term momentum, dual-momentum style rotation across CSI300 / CSI500 / ChiNext / CSI1000 / GZ2000).
  - Strictly separated into:
      TRAIN: 2009-01-01 .. 2016-12-31 (8 years)
      OOS10: 2017-01-01 .. 2026-12-25 (10 years untouched out-of-sample!)
      OOS6:  2021-01-01 .. 2026-12-25 (recent 6 years post-quant/registration-system regime!)
  - All signals decided at T-day close, executed at T+1 open with 0.10% round-trip ETF cost (zero stamp duty).
  - Zero cash yield (0%) reported cleanly so there is zero interest-rate inflation.
"""
from __future__ import annotations

import sys
from pathlib import Path
import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
PSF = REPO / "platform_stand_follow_20261225"
KDATA_DAY = REPO.parents[1] / "kdata" / "parquet" / "day" / "none"
OUT = Path(__file__).resolve().parent

sys.path.insert(0, str(PSF))
import local_data as LD  # noqa: E402
sys.path.insert(0, str(OUT))
import exp1_benchmark_etf as E1  # noqa: E402


def build_macro_features() -> pd.DataFrame:
    m = pd.read_csv(LD.latest_market_csv(), parse_dates=["date"]).sort_values("date").reset_index(drop=True)
    m["date"] = m["date"].dt.normalize()
    m["r5"] = m["idx"] / m["idx"].shift(5) - 1.0
    m["r10"] = m["idx"] / m["idx"].shift(10) - 1.0
    m["r20"] = m["idx"] / m["idx"].shift(20) - 1.0
    m["r60"] = m["idx"] / m["idx"].shift(60) - 1.0
    m["b_ma5"] = m["breadth60"].rolling(5).mean()
    m["b_ma10"] = m["breadth60"].rolling(10).mean()
    m["b_ma20"] = m["breadth60"].rolling(20).mean()
    m["b_chg5"] = m["breadth60"] - m["breadth60"].shift(5)
    m["b_chg10"] = m["breadth60"] - m["breadth60"].shift(10)
    m["adv_ma5"] = m["adv"].rolling(5).mean()
    m["adv_ma10"] = m["adv"].rolling(10).mean()
    # Volatility of EW index (20d realized vol)
    m["vol20"] = m["ret"].rolling(20).std() * np.sqrt(244)
    return m


def load_clean_indices() -> dict[str, pd.DataFrame]:
    """Load split-free broad indices covering A-share size & style spectrum."""
    return {
        "HS300": E1.load_index("SH", "000300"),   # 510300 (2002+)
        "ZZ500": E1.load_index("SH", "000905"),   # 510500 (2005+)
        "CYB":   E1.load_index("SZ", "399006"),   # 159915 (2010-06+)
        "ZZ1000": E1.load_index("SH", "000852"),  # 512100 (2014-10+)
        "GZ2000": E1.load_index("SZ", "399303"),  # 563300/159628 proxy (2014-03+)
        "SZ50":  E1.load_index("SH", "000016"),   # 510050 (2004+)
    }


def eval_single_regime(idx_df: pd.DataFrame, mkt: pd.DataFrame, weight_fn, fee_rt=0.001) -> dict:
    df = idx_df.merge(mkt, on="date", how="inner").sort_values("date").reset_index(drop=True)
    sig_w = df.apply(weight_fn, axis=1).values.astype(float)
    tw = np.zeros(len(df))
    tw[1:] = sig_w[:-1]  # T close -> T+1 open

    o = df["open"].values
    c = df["close"].values
    nav = np.ones(len(df))
    cur_w = 0.0
    turnover = 0.0
    for i in range(1, len(df)):
        nav_o = nav[i - 1] * (1.0 + cur_w * (o[i] / c[i - 1] - 1.0))
        dw = abs(tw[i] - cur_w)
        turnover += dw
        nav_a = nav_o * (1.0 - dw * (fee_rt / 2.0))
        cur_w = tw[i]
        nav[i] = nav_a * (1.0 + cur_w * (c[i] / o[i] - 1.0))
    df["nav"] = nav
    df["w"] = tw

    out = {}
    for pname, s_dt, e_dt in [
        ("TRAIN_09_16", "2009-01-01", "2016-12-31"),
        ("OOS_17_26", "2017-01-01", "2026-12-25"),
        ("OOS_21_26", "2021-01-01", "2026-12-25"),
        ("FULL_09_26", "2009-01-01", "2026-12-25"),
    ]:
        sub = df[(df["date"] >= s_dt) & (df["date"] <= e_dt)]
        if len(sub) < 100:
            out[pname] = None
            continue
        m = E1.nav_metrics(sub["date"], sub["nav"].values, sub["w"].values)
        # Annualized one-way turnover in period
        dw_p = np.abs(np.diff(sub["w"].values, prepend=sub["w"].values[0])).sum()
        yrs = len(sub) / 244.0
        m["ann_turn"] = float(dw_p / yrs)
        out[pname] = m
    return out


def sim_dual_momentum_rotation(indices: dict[str, pd.DataFrame], mkt: pd.DataFrame,
                               pool_names: list[str], weight_fn,
                               mom_lookback: int = 20, top_k: int = 1,
                               rebal_gap_days: int = 5, require_pos_mom: bool = True,
                               fee_rt: float = 0.001, start_date: str = "2009-01-01",
                               end_date: str = "2026-12-25") -> tuple[pd.DataFrame, dict]:
    """Dual-Momentum Broad Index ETF Rotation gated by Macro Regime.

    At T-day close:
      1. Macro regime weight_fn(row) gives total target equity budget W_tot in [0, 1].
      2. Among available indices in pool_names (that have >= mom_lookback bars up to T):
         compute momentum = close[T] / close[T - mom_lookback] - 1.
      3. Pick top_k indices (if require_pos_mom, only those with mom > 0; unused weight stays in cash).
      4. To avoid daily whipsaw churn, only switch *which* index is held if >= rebal_gap_days since last switch
         (regime entry/exit W_tot changes always execute immediately at T+1 open!).
      5. Execute target weights at T+1 open with half-RT fee on |dw|.
    """
    cal_df = mkt[(mkt["date"] >= start_date) & (mkt["date"] <= end_date)].sort_values("date").reset_index(drop=True)
    dates = cal_df["date"].values
    n = len(dates)
    m = len(pool_names)

    O = np.full((n, m), np.nan)
    C = np.full((n, m), np.nan)
    MOM = np.full((n, m), np.nan)

    for j, name in enumerate(pool_names):
        idf = indices[name].copy()
        idf["mom"] = idf["close"] / idf["close"].shift(mom_lookback) - 1.0
        mg = cal_df[["date"]].merge(idf[["date", "open", "close", "mom"]], on="date", how="left")
        O[:, j] = mg["open"].values
        C[:, j] = mg["close"].values
        MOM[:, j] = mg["mom"].values

    W_tot_sig = cal_df.apply(weight_fn, axis=1).values.astype(float)
    target_W = np.zeros((n, m))
    last_picks: list[int] = []
    days_since_rot = 999

    for t in range(n - 1):  # signal at t close -> target for t+1 open
        wt = W_tot_sig[t]
        if wt <= 1e-9:
            last_picks = []
            days_since_rot = 999
            continue
        # Available indices that have valid momentum at t AND valid open/close at t+1
        avail = [j for j in range(m) if np.isfinite(MOM[t, j]) and np.isfinite(O[t + 1, j]) and np.isfinite(C[t + 1, j])]
        if not avail:
            continue
        # Decide picks
        if (not last_picks) or (days_since_rot >= rebal_gap_days) or any(j not in avail for j in last_picks):
            ranked = sorted(avail, key=lambda j: MOM[t, j], reverse=True)
            if require_pos_mom:
                ranked = [j for j in ranked if MOM[t, j] > 0.0]
            picks = ranked[:top_k]
            if picks != last_picks:
                last_picks = picks
                days_since_rot = 0
            else:
                days_since_rot += 1
        else:
            # Keep previous picks if still positive momentum (if require_pos_mom)
            if require_pos_mom:
                picks = [j for j in last_picks if MOM[t, j] > 0.0]
                if not picks:
                    last_picks = []
            else:
                picks = last_picks
            days_since_rot += 1

        if picks:
            each = wt / len(picks)
            for j in picks:
                target_W[t + 1, j] = each

    # Simulate exact daily MTM NAV (open-to-close + overnight)
    nav = np.ones(n)
    cur_W = np.zeros(m)
    tot_expo = np.zeros(n)
    daily_turn = np.zeros(n)

    for i in range(1, n):
        # Overnight on existing weights
        on_ret = 0.0
        for j in range(m):
            if cur_W[j] > 0 and np.isfinite(O[i, j]) and np.isfinite(C[i - 1, j]) and C[i - 1, j] > 0:
                on_ret += cur_W[j] * (O[i, j] / C[i - 1, j] - 1.0)
        nav_o = nav[i - 1] * (1.0 + on_ret)
        dw = float(np.abs(target_W[i] - cur_W).sum())
        daily_turn[i] = dw
        nav_a = nav_o * (1.0 - dw * (fee_rt / 2.0))
        cur_W = target_W[i].copy()
        id_ret = 0.0
        for j in range(m):
            if cur_W[j] > 0 and np.isfinite(C[i, j]) and np.isfinite(O[i, j]) and O[i, j] > 0:
                id_ret += cur_W[j] * (C[i, j] / O[i, j] - 1.0)
        nav[i] = nav_a * (1.0 + id_ret)
        tot_expo[i] = float(cur_W.sum())

    res_df = pd.DataFrame({"date": dates, "nav": nav, "expo": tot_expo, "turn": daily_turn})
    for j, name in enumerate(pool_names):
        res_df[f"w_{name}"] = target_W[:, j]

    metrics_by_period = {}
    for pname, s_dt, e_dt in [
        ("TRAIN_09_16", "2009-01-01", "2016-12-31"),
        ("OOS_17_26", "2017-01-01", "2026-12-25"),
        ("OOS_21_26", "2021-01-01", "2026-12-25"),
        ("FULL_09_26", "2009-01-01", "2026-12-25"),
    ]:
        sub = res_df[(res_df["date"] >= s_dt) & (res_df["date"] <= e_dt)]
        if len(sub) < 100:
            continue
        mm = E1.nav_metrics(sub["date"], sub["nav"].values, sub["expo"].values)
        mm["ann_turn"] = float(sub["turn"].sum() / (len(sub) / 244.0))
        metrics_by_period[pname] = mm
    return res_df, metrics_by_period


def main():
    pd.set_option("display.width", 260)
    pd.set_option("display.max_columns", 25)
    mkt = build_macro_features()
    indices = load_clean_indices()

    # -------------------------------------------------------------------------
    # Diagnostic 1: WHY was 0.6<b<=0.8 & r20>5% negative? Rising vs Falling breadth!
    # -------------------------------------------------------------------------
    print("=" * 95)
    print("诊断 1: 宽度状态 × 宽度斜率 (扩张 vs 回落) 对次日全A等权 & 中证500 收益的真实机制 (仅看2009-2016训练集!)")
    print("=" * 95)
    zz500 = indices["ZZ500"].copy()
    zz500["next_oc"] = zz500["close"].shift(-1) / zz500["open"].shift(-1) - 1.0
    zz500["next_cc"] = zz500["close"].shift(-1) / zz500["close"] - 1.0
    dm = mkt.merge(zz500[["date", "next_cc"]], on="date", how="inner")
    dm["next_ew"] = dm["ret"].shift(-1)
    dm_tr = dm[(dm["date"] >= "2009-01-01") & (dm["date"] <= "2016-12-31")].copy()
    dm_oo = dm[(dm["date"] >= "2017-01-01") & (dm["date"] <= "2026-12-25")].copy()

    def bucket_diag(d, label):
        d = d.dropna(subset=["breadth60", "b_ma10", "r20", "next_cc"])
        d["b_bin"] = pd.cut(d["breadth60"], [0, 0.3, 0.6, 0.8, 1.01], labels=["<0.3", "0.3-0.6", "0.6-0.8", ">0.8"])
        d["b_up"] = d["breadth60"] > d["b_ma10"]
        g = d.groupby(["b_bin", "b_up"], observed=True).agg(
            days=("next_cc", "size"),
            zz500_ann=("next_cc", lambda s: s.mean() * 244 * 100),
            ew_ann=("next_ew", lambda s: s.mean() * 244 * 100),
            zz500_sr=("next_cc", lambda s: s.mean() / s.std() * np.sqrt(244) if s.std() > 0 else np.nan),
        ).reset_index()
        print(f"\n[{label}]")
        print(g.round(2).to_string(index=False))

    bucket_diag(dm_tr, "TRAIN 2009-2016")
    bucket_diag(dm_oo, "OOS   2017-2026 (验证机制是否跨年代一致!)")

    # -------------------------------------------------------------------------
    # Test Clean, First-Principles Macro Regime Rules on ZZ500 (full 2009-2026) & ZZ1000/GZ2000 (2015-2026)
    # -------------------------------------------------------------------------
    print("\n" + "=" * 95)
    print("实验 A: 第一性原理宏观择时规则对比 (零挖洞, 对比中证500 2009-2016训练 vs 2017-2026严格样本外)")
    print("=" * 95)
    regimes = {
        "R0_买入持有(100%)": lambda r: 1.0,
        "R1_宽度扩张(b > b_ma10)": lambda r: 1.0 if (pd.notna(r.b_ma10) and r.breadth60 > r.b_ma10) else 0.0,
        "R2_宽度扩张(b > b_ma20)": lambda r: 1.0 if (pd.notna(r.b_ma20) and r.breadth60 > r.b_ma20) else 0.0,
        "R3_宽度扩张且非空头(b>b_ma10 & r20>0)": lambda r: 1.0 if (pd.notna(r.b_ma10) and r.breadth60 > r.b_ma10 and r.r20 > 0) else 0.0,
        "R4_宽度扩张或强尾风(b>b_ma10 OR b>0.8)": lambda r: 1.0 if (pd.notna(r.b_ma10) and (r.breadth60 > r.b_ma10 or r.breadth60 > 0.8)) else 0.0,
        "R5_双信号扩张(b>b_ma10 & adv_ma5>0.5)": lambda r: 1.0 if (pd.notna(r.b_ma10) and r.breadth60 > r.b_ma10 and r.adv_ma5 > 0.5) else 0.0,
        "R6_三档平滑仓位(b>b_ma10+0.5, r20>0+0.5)": lambda r: (0.5 if (pd.notna(r.b_ma10) and r.breadth60 > r.b_ma10) else 0.0) + (0.5 if (pd.notna(r.r20) and r.r20 > 0) else 0.0),
        "R7_动量+宽度共振(b>b_ma20 & idx>ma20)": lambda r: 1.0 if (pd.notna(r.b_ma20) and r.breadth60 > r.b_ma20 and r.idx > r.ma20) else 0.0,
        "R8_强推力(b_chg5>0.03 OR b>0.8)": lambda r: 1.0 if (pd.notna(r.b_chg5) and (r.b_chg5 > 0.03 or r.breadth60 > 0.8)) else 0.0,
        "R9_原非C(对照·含样本内空洞)": lambda r: 1.0 if (r.breadth60 > 0.8 or (r.breadth60 <= 0.6 and pd.notna(r.r20) and r.r20 > 0.05)) else 0.0,
    }

    rows_a = []
    for rname, wfn in regimes.items():
        res = eval_single_regime(indices["ZZ500"], mkt, wfn)
        row = dict(regime=rname)
        for p in ["TRAIN_09_16", "OOS_17_26", "OOS_21_26"]:
            m = res[p]
            row[f"{p}_cagr"] = m["cagr"] * 100
            row[f"{p}_dd"] = m["maxdd"] * 100
            row[f"{p}_sr"] = m["sharpe"]
            if p == "OOS_17_26":
                row["OOS_expo"] = m["avg_expo"] * 100
                row["OOS_turn"] = m["ann_turn"]
        rows_a.append(row)
    df_a = pd.DataFrame(rows_a)
    df_a.to_csv(OUT / "k2_macro_regimes_zz500.csv", index=False)
    print(df_a.round(2).to_string(index=False))

    # Also evaluate on ZZ1000 & GZ2000 for 2017-2026 & 2021-2026
    print("\n[实验 A2] 同样规则在 中证1000 / 国证2000 / 创业板指 的严格样本外表现 (2017-2026 & 2021-2026):")
    rows_a2 = []
    for idx_name in ["ZZ1000", "GZ2000", "CYB", "HS300"]:
        for rname, wfn in regimes.items():
            res = eval_single_regime(indices[idx_name], mkt, wfn)
            m17 = res["OOS_17_26"]
            m21 = res["OOS_21_26"]
            rows_a2.append(dict(
                idx=idx_name, regime=rname,
                cagr17=m17["cagr"]*100, dd17=m17["maxdd"]*100, sr17=m17["sharpe"], cal17=m17["calmar"],
                cagr21=m21["cagr"]*100, dd21=m21["maxdd"]*100, sr21=m21["sharpe"],
                expo17=m17["avg_expo"]*100, turn17=m17["ann_turn"],
            ))
    df_a2 = pd.DataFrame(rows_a2)
    df_a2.to_csv(OUT / "k2_macro_regimes_multi_idx.csv", index=False)
    for idx_name in ["ZZ1000", "GZ2000", "CYB", "HS300"]:
        print(f"\n--- {idx_name} ---")
        print(df_a2[df_a2["idx"] == idx_name].drop(columns=["idx"]).round(2).to_string(index=False))

    # -------------------------------------------------------------------------
    # Experiment B: Dual-Momentum Broad ETF Style Rotation + Macro Regime Gate
    # Pool: {HS300, ZZ500, CYB, ZZ1000} (all 4 have multi-billion liquid A-share ETFs: 510300, 510500, 159915, 512100!)
    # -------------------------------------------------------------------------
    print("\n" + "=" * 95)
    print("实验 B: 宽基风格轮动 (510300/510500/159915/512100) × 宏观择时门控 (2009-2016训练 vs 2017-2026严格OOS)")
    print("=" * 95)
    pool4 = ["HS300", "ZZ500", "CYB", "ZZ1000"]
    pool5 = ["HS300", "ZZ500", "CYB", "ZZ1000", "GZ2000"]

    rot_configs = [
        ("纯轮动无宏观门(Top1, L=20, 正动量)", pool4, lambda r: 1.0, 20, 1, 5, True),
        ("纯轮动无宏观门(Top2, L=20, 正动量)", pool4, lambda r: 1.0, 20, 2, 5, True),
        ("纯轮动无宏观门(Top1, L=40, 正动量)", pool4, lambda r: 1.0, 40, 1, 5, True),
        ("R1(b>b_ma10) + 轮动Top1(L=20)", pool4, regimes["R1_宽度扩张(b > b_ma10)"], 20, 1, 5, True),
        ("R1(b>b_ma10) + 轮动Top2(L=20)", pool4, regimes["R1_宽度扩张(b > b_ma10)"], 20, 2, 5, True),
        ("R2(b>b_ma20) + 轮动Top1(L=20)", pool4, regimes["R2_宽度扩张(b > b_ma20)"], 20, 1, 5, True),
        ("R3(b>b_ma10&r20>0) + 轮动Top1(L=20)", pool4, regimes["R3_宽度扩张且非空头(b>b_ma10 & r20>0)"], 20, 1, 5, True),
        ("R3(b>b_ma10&r20>0) + 轮动Top2(L=20)", pool4, regimes["R3_宽度扩张且非空头(b>b_ma10 & r20>0)"], 20, 2, 5, True),
        ("R4(b>b_ma10|b>0.8) + 轮动Top1(L=20)", pool4, regimes["R4_宽度扩张或强尾风(b>b_ma10 OR b>0.8)"], 20, 1, 5, True),
        ("R4(b>b_ma10|b>0.8) + 轮动Top2(L=20)", pool4, regimes["R4_宽度扩张或强尾风(b>b_ma10 OR b>0.8)"], 20, 2, 5, True),
        ("R6(平滑双因子) + 轮动Top1(L=20)", pool4, regimes["R6_三档平滑仓位(b>b_ma10+0.5, r20>0+0.5)"], 20, 1, 5, True),
        ("R6(平滑双因子) + 轮动Top2(L=20)", pool4, regimes["R6_三档平滑仓位(b>b_ma10+0.5, r20>0+0.5)"], 20, 2, 5, True),
        ("R7(b>b_ma20&idx>ma20) + 轮动Top1(L=20)", pool4, regimes["R7_动量+宽度共振(b>b_ma20 & idx>ma20)"], 20, 1, 5, True),
        ("R9(原非C) + 轮动Top1(L=20)", pool4, regimes["R9_原非C(对照·含样本内空洞)"], 20, 1, 5, True),
        ("R9(原非C) + 轮动Top2(L=20)", pool4, regimes["R9_原非C(对照·含样本内空洞)"], 20, 2, 5, True),
        ("R4 + 5指含GZ2000 轮动Top2(L=20)", pool5, regimes["R4_宽度扩张或强尾风(b>b_ma10 OR b>0.8)"], 20, 2, 5, True),
    ]

    rows_b = []
    for clab, pl, wfn, lb, tk, rg, pm in rot_configs:
        _, mp = sim_dual_momentum_rotation(indices, mkt, pl, wfn, mom_lookback=lb, top_k=tk, rebal_gap_days=rg, require_pos_mom=pm)
        row = dict(config=clab)
        for p in ["TRAIN_09_16", "OOS_17_26", "OOS_21_26", "FULL_09_26"]:
            mm = mp[p]
            row[f"{p[:4]}_cagr"] = mm["cagr"] * 100
            row[f"{p[:4]}_dd"] = mm["maxdd"] * 100
            row[f"{p[:4]}_sr"] = mm["sharpe"]
            if p == "OOS_17_26":
                row["O17_cagr"] = mm["cagr"] * 100
                row["O17_dd"] = mm["maxdd"] * 100
                row["O17_sr"] = mm["sharpe"]
                row["O17_expo"] = mm["avg_expo"] * 100
                row["O17_turn"] = mm["ann_turn"]
            if p == "OOS_21_26":
                row["O21_cagr"] = mm["cagr"] * 100
                row["O21_dd"] = mm["maxdd"] * 100
                row["O21_sr"] = mm["sharpe"]
        rows_b.append(dict(
            config=clab,
            TR_cagr=mp["TRAIN_09_16"]["cagr"]*100, TR_dd=mp["TRAIN_09_16"]["maxdd"]*100, TR_sr=mp["TRAIN_09_16"]["sharpe"],
            O17_cagr=mp["OOS_17_26"]["cagr"]*100, O17_dd=mp["OOS_17_26"]["maxdd"]*100, O17_sr=mp["OOS_17_26"]["sharpe"],
            O21_cagr=mp["OOS_21_26"]["cagr"]*100, O21_dd=mp["OOS_21_26"]["maxdd"]*100, O21_sr=mp["OOS_21_26"]["sharpe"],
            FULL_cagr=mp["FULL_09_26"]["cagr"]*100, FULL_dd=mp["FULL_09_26"]["maxdd"]*100, FULL_sr=mp["FULL_09_26"]["sharpe"],
            O17_expo=mp["OOS_17_26"]["avg_expo"]*100, O17_turn=mp["OOS_17_26"]["ann_turn"],
        ))
    df_b = pd.DataFrame(rows_b)
    df_b.to_csv(OUT / "k2_etf_rotation_screening.csv", index=False)
    print(df_b.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
