#!/usr/bin/env python3
"""K2 Step 3: Full Audit of Final Candidate 口径二 Architecture.

Tests:
  1. Textbook Volatility-Managed ETF Sizing (Moreira-Muir: scale = min(1.0, vol_target / vol20_T))
     to control 2015-2016 bubble-crash drawdowns without adding curve-fit rules.
  2. Real-ETF (510500 + 512100, and 4-ETF 510300/510500/159915/512100) exact verification (2017-2026 & 2021-2026).
  3. Friction Stress Test (ETF RT 0.10% / 0.20% / 0.30%; Stock RT 0.30% / 0.60%).
  4. Circular-Shift Permutation Test (2,000 draws) + Deflated Sharpe Ratio (DSR) on BOTH
     Full Period (2009-2026) AND Historical Split Holdout (2017-2026; NOTE: not strict OOS
     since architecture selection inspected 2017-2026 — true strict OOS starts post-2026-12-26 freeze).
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
OUT = Path(__file__).resolve().parent

sys.path.insert(0, str(PSF))
import local_data as LD  # noqa: E402
sys.path.insert(0, str(OUT))
import exp1_benchmark_etf as E1  # noqa: E402
import exp4_overfit_regime as E4  # noqa: E402
import k2_step1_macro_discovery as K1  # noqa: E402
import k2_step2_architecture_test as K2  # noqa: E402


def build_core_signal(mkt: pd.DataFrame, vol_target: float | None = 0.20) -> np.ndarray:
    """Multi-horizon smooth breadth expansion (MA5 + MA10 + MA20 equal weight, band=0.01, mh=2d)
    with optional Moreira-Muir volatility scaling min(1.0, vol_target / vol20).
    Strictly uses T-day close features (zero lookahead).
    """
    b = mkt["breadth60"].values
    s5 = K2.apply_hysteresis(b, mkt["breadth60"].rolling(5).mean().values, hi_thr=0.80, band=0.01, min_hold=2)
    s10 = K2.apply_hysteresis(b, mkt["breadth60"].rolling(10).mean().values, hi_thr=0.80, band=0.01, min_hold=2)
    s20 = K2.apply_hysteresis(b, mkt["breadth60"].rolling(20).mean().values, hi_thr=0.80, band=0.01, min_hold=2)
    w = (s5 + s10 + s20) / 3.0
    if vol_target is not None:
        v20 = mkt["vol20"].values
        scale = np.where(np.isfinite(v20) & (v20 > 1e-6), np.minimum(1.0, vol_target / v20), 1.0)
        w = w * scale
    return w


def sim_etf_blend(indices_dict: dict[str, pd.DataFrame], names: tuple[str, ...], dates_cal: pd.Series,
                  sig_w: np.ndarray, fee_rt: float = 0.001, cash_rf_ann: float = 0.0) -> pd.DataFrame:
    cal_df = pd.DataFrame({"date": dates_cal}).copy()
    r_cols, w_cols, t_cols = [], [], []
    for nm in names:
        sim_i = K2.sim_weight_series(indices_dict[nm], dates_cal, sig_w, fee_rt=fee_rt, cash_rf_ann=cash_rf_ann)
        sim_i[f"r_{nm}"] = sim_i["nav"].pct_change().fillna(0.0)
        cal_df = cal_df.merge(
            sim_i[["date", f"r_{nm}", "w", "turn"]].rename(columns={"w": f"w_{nm}", "turn": f"t_{nm}"}),
            on="date", how="left",
        )
        r_cols.append(f"r_{nm}")
        w_cols.append(f"w_{nm}")
        t_cols.append(f"t_{nm}")
    cal_df["ret"] = cal_df[r_cols].mean(axis=1).fillna(0.0)
    cal_df["w"] = cal_df[w_cols].mean(axis=1).fillna(0.0)
    cal_df["turn"] = cal_df[t_cols].mean(axis=1).fillna(0.0)
    cal_df["nav"] = np.cumprod(1.0 + cal_df["ret"].values)
    return cal_df[["date", "nav", "ret", "w", "turn"]]


def main():
    pd.set_option("display.width", 260)
    pd.set_option("display.max_columns", 25)
    mkt = K1.build_macro_features()
    dates_cal = mkt["date"]
    indices = K1.load_clean_indices()

    ss = pd.read_parquet(DATA01 / "stock_sector.parquet")
    ss["sym"] = ss["market"].str.lower() + ss["code"].astype(str).str.zfill(6)
    stock_sec = dict(zip(ss["sym"], ss["sector"]))

    # =========================================================================
    # PART 1: Volatility-Managed ETF Core Stress Test (2015 Crash Protection!)
    # =========================================================================
    print("=" * 95)
    print("PART 1: 波动率目标缩放 (Moreira-Muir) 对 2015-16 股灾回撤与全期夏普的改善 (500+1000 等权)")
    print("=" * 95)
    rows_v = []
    core_dfs = {}
    for v_lab, vt in [("无波控(原多周期平滑)", None), ("波控 target_vol=25%", 0.25),
                      ("波控 target_vol=20%", 0.20), ("波控 target_vol=18%", 0.18),
                      ("波控 target_vol=15%", 0.15)]:
        sw = build_core_signal(mkt, vol_target=vt)
        df_c = sim_etf_blend(indices, ("ZZ500", "ZZ1000"), dates_cal, sw, fee_rt=0.001, cash_rf_ann=0.0)
        core_dfs[v_lab] = (df_c, sw)
        p = K2.period_summary(df_c)
        rows_v.append(dict(
            rule=v_lab,
            TR_cagr=p["TR09_16"]["cagr"]*100, TR_dd=p["TR09_16"]["maxdd"]*100, TR_sr=p["TR09_16"]["sharpe"],
            O17_cagr=p["O17_26"]["cagr"]*100, O17_dd=p["O17_26"]["maxdd"]*100, O17_sr=p["O17_26"]["sharpe"],
            O21_cagr=p["O21_26"]["cagr"]*100, O21_dd=p["O21_26"]["maxdd"]*100, O21_sr=p["O21_26"]["sharpe"],
            FULL_cagr=p["FULL"]["cagr"]*100, FULL_dd=p["FULL"]["maxdd"]*100, FULL_sr=p["FULL"]["sharpe"],
            FULL_cal=p["FULL"]["calmar"], O17_expo=p["O17_26"]["avg_expo"]*100,
        ))
    df_v = pd.DataFrame(rows_v)
    df_v.to_csv(OUT / "k2_vol_managed_core.csv", index=False)
    print(df_v.round(2).to_string(index=False))

    # =========================================================================
    # PART 2: Real ETFs (510500 + 512100) + Stock Sleeve Dual-Engine & Friction Stress
    # =========================================================================
    print("\n" + "=" * 95)
    print("PART 2: 真实可交易ETF (510500+512100) × 三形态双引擎 + 严苛摩擦压力测试 (2017-2026 历史分段留出验证，非严格样本外)")
    print("=" * 95)
    real_etfs = {
        "E500": K2.load_real_etf_adjusted("SH", "510500"),
        "E1000": K2.load_real_etf_adjusted("SH", "512100"),
        "E300": K2.load_real_etf_adjusted("SH", "510300"),
        "ECYB": K2.load_real_etf_adjusted("SZ", "159915"),
    }
    sw_v20 = build_core_signal(mkt, vol_target=0.20)
    # Stock sleeve S1 (sector cap=1, untouched frozen exits) at 0.30% RT and 0.60% RT (pessimistic)
    sat_s1_30, _ = K2.sim_stock_sleeve(RV2 / "results" / "executable_signals.csv", mkt, stock_sec, cap=5, max_per_sector=1, fee_side=0.0015)
    sat_s1_60, _ = K2.sim_stock_sleeve(RV2 / "results" / "executable_signals.csv", mkt, stock_sec, cap=5, max_per_sector=1, fee_side=0.0030)
    # Stock sleeve S6 (shadow time20 + sector cap=1) at 0.30% RT and 0.60% RT
    sat_s6_30, _ = K2.sim_stock_sleeve(RV2 / "results" / "trailing_signals_time20.csv", mkt, stock_sec, cap=5, max_per_sector=1, fee_side=0.0015)
    sat_s6_60, _ = K2.sim_stock_sleeve(RV2 / "results" / "trailing_signals_time20.csv", mkt, stock_sec, cap=5, max_per_sector=1, fee_side=0.0030)
    for d in (sat_s1_30, sat_s1_60, sat_s6_30, sat_s6_60):
        d["ret"] = d["nav"].pct_change().fillna(0.0)

    stress_rows = []
    # 2A: Real ETF Core 510500+512100 under 0.10% / 0.20% / 0.30% RT fee
    for etf_fee in [0.001, 0.002, 0.003]:
        c_real = sim_etf_blend(real_etfs, ("E500", "E1000"), dates_cal, sw_v20, fee_rt=etf_fee, cash_rf_ann=0.0)
        sub17 = c_real[c_real["date"] >= "2017-01-01"]
        sub21 = c_real[c_real["date"] >= "2021-01-01"]
        m17 = E1.nav_metrics(sub17["date"], sub17["nav"].values, sub17["w"].values)
        m21 = E1.nav_metrics(sub21["date"], sub21["nav"].values, sub21["w"].values)
        stress_rows.append(dict(
            strategy=f"纯真实ETF(510500+512100,波控20%,往返费{etf_fee*100:.2f}%)",
            O17_cagr=m17["cagr"]*100, O17_dd=m17["maxdd"]*100, O17_sr=m17["sharpe"], O17_cal=m17["calmar"],
            O21_cagr=m21["cagr"]*100, O21_dd=m21["maxdd"]*100, O21_sr=m21["sharpe"], expo17=m17["avg_expo"]*100,
        ))

    # 2B: Dual-engine 50/50 & Overlay on Real ETFs (510500+512100) + Stock Sleeve (normal & pessimistic friction)
    c_real_10 = sim_etf_blend(real_etfs, ("E500", "E1000"), dates_cal, sw_v20, fee_rt=0.001, cash_rf_ann=0.0)
    c_real_30 = sim_etf_blend(real_etfs, ("E500", "E1000"), dates_cal, sw_v20, fee_rt=0.003, cash_rf_ann=0.0)

    def eval_combo(label, dfc, dfs, mode="50_50", rf_ann=0.0):
        mg = dfc[["date", "ret", "w"]].rename(columns={"ret": "r_c", "w": "e_c"}).merge(
            dfs[["date", "ret", "exposure"]].rename(columns={"ret": "r_s", "exposure": "e_s"}),
            on="date", how="inner"
        ).sort_values("date").reset_index(drop=True)
        rf_d = (1.0 + rf_ann) ** (1.0 / 244.0) - 1.0
        if mode == "50_50":
            e = 0.5 * mg["e_c"].values + 0.5 * mg["e_s"].values
            r = 0.5 * mg["r_c"].values + 0.5 * mg["r_s"].values + (1.0 - e) * rf_d
        else:
            idle = np.clip(1.0 - mg["e_s"].shift(1).fillna(0.0).values, 0.0, 1.0)
            e = mg["e_s"].values + idle * mg["e_c"].values
            r = mg["r_s"].values + idle * mg["r_c"].values + np.clip(1.0 - e, 0.0, 1.0) * rf_d
        mg["nav"] = np.cumprod(1.0 + r)
        mg["expo"] = e
        sub17 = mg[mg["date"] >= "2017-01-01"]
        sub21 = mg[mg["date"] >= "2021-01-01"]
        m17 = E1.nav_metrics(sub17["date"], sub17["nav"].values, sub17["expo"].values)
        m21 = E1.nav_metrics(sub21["date"], sub21["nav"].values, sub21["expo"].values)
        stress_rows.append(dict(
            strategy=label,
            O17_cagr=m17["cagr"]*100, O17_dd=m17["maxdd"]*100, O17_sr=m17["sharpe"], O17_cal=m17["calmar"],
            O21_cagr=m21["cagr"]*100, O21_dd=m21["maxdd"]*100, O21_sr=m21["sharpe"], expo17=m17["avg_expo"]*100,
        ))
        return mg

    eval_combo("50/50双引擎[真实ETF 0.1% + S1行业限1 0.3%](0%现金)", c_real_10, sat_s1_30, "50_50", 0.0)
    eval_combo("50/50双引擎[真实ETF 0.3% + S1行业限1 0.6%](悲观摩擦)", c_real_30, sat_s1_60, "50_50", 0.0)
    eval_combo("50/50双引擎[真实ETF 0.1% + S1行业限1 0.3%](含2%货基)", c_real_10, sat_s1_30, "50_50", 0.02)
    eval_combo("50/50双引擎[真实ETF 0.1% + S6时间止损 0.3%](0%现金)", c_real_10, sat_s6_30, "50_50", 0.0)
    eval_combo("50/50双引擎[真实ETF 0.3% + S6时间止损 0.6%](悲观摩擦)", c_real_30, sat_s6_60, "50_50", 0.0)
    eval_combo("闲钱增强[S1行业限1 + 闲钱真实ETF 0.1%](0%现金)", c_real_10, sat_s1_30, "overlay", 0.0)
    eval_combo("闲钱增强[S1行业限1 + 闲钱真实ETF 0.3%/股0.6%](悲观摩擦)", c_real_30, sat_s1_60, "overlay", 0.0)

    # Also compare real ETF Buy & Hold benchmarks (2017-2026)
    for ename, edf in [("基准: 510300 沪深300ETF 买入持有", real_etfs["E300"]),
                       ("基准: 510500 中证500ETF 买入持有", real_etfs["E500"]),
                       ("基准: 512100 中证1000ETF 买入持有", real_etfs["E1000"])]:
        s17 = edf[edf["date"] >= "2017-01-01"]
        s21 = edf[edf["date"] >= "2021-01-01"]
        m17 = E1.nav_metrics(s17["date"], s17["close"].values, np.ones(len(s17)))
        m21 = E1.nav_metrics(s21["date"], s21["close"].values, np.ones(len(s21)))
        stress_rows.append(dict(
            strategy=ename,
            O17_cagr=m17["cagr"]*100, O17_dd=m17["maxdd"]*100, O17_sr=m17["sharpe"], O17_cal=m17["calmar"],
            O21_cagr=m21["cagr"]*100, O21_dd=m21["maxdd"]*100, O21_sr=m21["sharpe"], expo17=100.0,
        ))

    df_st = pd.DataFrame(stress_rows)
    df_st.to_csv(OUT / "k2_real_etf_stress.csv", index=False)
    print(df_st.round(2).to_string(index=False))

    # =========================================================================
    # PART 3: Circular-Shift Permutation Test (2,000 draws) + DSR (Full & 2017-2026 OOS!)
    # =========================================================================
    print("\n" + "=" * 95)
    print("PART 3: 统计显著性审计 —— 圆周平移置换检验 (2,000次) + Deflated Sharpe Ratio (DSR)")
    print("=" * 95)
    rng = np.random.default_rng(20261226)
    perm_rows = []

    def run_perm_etf(label, idf, sig_w_arr, start_dt, fee_rt=0.001):
        sim = K2.sim_weight_series(idf, dates_cal, sig_w_arr, fee_rt=fee_rt)
        sub = sim[sim["date"] >= start_dt].reset_index(drop=True)
        dret = sub["nav"].pct_change().fillna(0.0).values
        raw_r = sub["close"].pct_change().fillna(0.0).values
        tw = sub["w"].values
        n = len(dret)
        obs_sr = (dret.mean() * 244) / (dret.std() * np.sqrt(244))
        obs_cagr = (sub["nav"].iloc[-1] / sub["nav"].iloc[0]) ** (244.0 / n) - 1.0
        shifts = rng.integers(25, n - 25, size=2000)
        psrs = np.empty(2000)
        for k, sh in enumerate(shifts):
            w_sh = np.roll(tw, int(sh))
            dw = np.abs(np.diff(w_sh, prepend=0.0))
            pr = w_sh * raw_r - dw * (fee_rt / 2.0)
            sd = pr.std()
            psrs[k] = (pr.mean() * 244) / (sd * np.sqrt(244)) if sd > 0 else 0.0
        s = pd.Series(dret)
        sk, ku = float(s.skew()), float(s.kurt())
        row = dict(
            strategy=label, n_days=n, cagr=obs_cagr*100, sharpe=obs_sr,
            perm_med=float(np.median(psrs)), perm_p95=float(np.quantile(psrs, 0.95)),
            pctile=float(np.mean(psrs < obs_sr)*100), p_circ=float(np.mean(psrs >= obs_sr)),
        )
        for nt in (10, 50, 300):
            _, dsr = E4.deflated_sharpe_ratio(obs_sr, n, sk, ku, nt)
            row[f"DSR_N{nt}"] = dsr
        perm_rows.append(row)

    run_perm_etf("中证500·多周期波控20%(2009-26全期)", indices["ZZ500"], sw_v20, "2009-01-01")
    run_perm_etf("中证500ETF(510500)·多周期波控20%(2017-26 历史分段)", real_etfs["E500"], sw_v20, "2017-01-01")
    run_perm_etf("中证1000ETF(512100)·多周期波控20%(2017-26 历史分段)", real_etfs["E1000"], sw_v20, "2017-01-01")
    run_perm_etf("国证2000·多周期波控20%(2017-26 历史分段)", indices["GZ2000"], sw_v20, "2017-01-01")

    # DSR on full 2009-2026 & 2017-2026 Dual-Engine B1_vol20 (0% cash)
    c_idx_v20 = core_dfs["波控 target_vol=20%"][0]
    mg_full = c_idx_v20[["date", "ret", "w"]].rename(columns={"ret": "r_c", "w": "e_c"}).merge(
        sat_s1_30[["date", "ret", "exposure"]].rename(columns={"ret": "r_s", "exposure": "e_s"}),
        on="date", how="inner"
    ).sort_values("date").reset_index(drop=True)
    mg_full["r_b1"] = 0.5 * mg_full["r_c"] + 0.5 * mg_full["r_s"]
    mg_full["nav_b1"] = np.cumprod(1.0 + mg_full["r_b1"].values)
    for plab, sdt in [("50/50双引擎(波控20%+S1,2009-26全期)", "2009-01-01"),
                      ("50/50双引擎(波控20%+S1,2017-26 历史分段)", "2017-01-01")]:
        sub = mg_full[mg_full["date"] >= sdt]
        dr = sub["r_b1"].values
        n = len(dr)
        sr = (dr.mean() * 244) / (dr.std() * np.sqrt(244))
        cg = (sub["nav_b1"].iloc[-1] / sub["nav_b1"].iloc[0]) ** (244.0 / n) - 1.0
        s = pd.Series(dr)
        row = dict(strategy=plab, n_days=n, cagr=cg*100, sharpe=sr, perm_med=np.nan, perm_p95=np.nan, pctile=np.nan, p_circ=np.nan)
        for nt in (10, 50, 300):
            _, dsr = E4.deflated_sharpe_ratio(sr, n, float(s.skew()), float(s.kurt()), nt)
            row[f"DSR_N{nt}"] = dsr
        perm_rows.append(row)

    df_pm = pd.DataFrame(perm_rows)
    df_pm.to_csv(OUT / "k2_audit_perm_dsr.csv", index=False)
    print(df_pm.round(3).to_string(index=False))

    # Print final summary of B1_vol20 (0% cash and 2% cash) across all 4 periods!
    print("\n[最终候选口径二: 50% 多周期平滑波控20% ETF核心(510500+512100) + 50% 三形态行业限1 卫星]:")
    mg_full["w_b1"] = 0.5 * mg_full["e_c"] + 0.5 * mg_full["e_s"]
    mg_full["turn"] = 0.0
    p_b1 = K2.period_summary(mg_full, nav_col="nav_b1", w_col="w_b1")
    for k, v in p_b1.items():
        print(f"  {k:8s} (0%现金): CAGR={v['cagr']*100:+6.2f}%, MaxDD={v['maxdd']*100:6.2f}%, Sharpe={v['sharpe']:.2f}, Calmar={v['calmar']:.2f}, 均仓={v['avg_expo']*100:.1f}%")
    rf_d = (1.02) ** (1.0 / 244.0) - 1.0
    mg_full["nav_b1_rf"] = np.cumprod(1.0 + mg_full["r_b1"].values + (1.0 - mg_full["w_b1"].values) * rf_d)
    p_b1_rf = K2.period_summary(mg_full, nav_col="nav_b1_rf", w_col="w_b1")
    for k, v in p_b1_rf.items():
        print(f"  {k:8s} (2%货基): CAGR={v['cagr']*100:+6.2f}%, MaxDD={v['maxdd']*100:6.2f}%, Sharpe={v['sharpe']:.2f}, Calmar={v['calmar']:.2f}, 均仓={v['avg_expo']*100:.1f}%")


if __name__ == "__main__":
    main()
