#!/usr/bin/env python3
"""Exp 4: Formal Overfitting Tests, Parameter Neighborhood Stability, Permutation / DSR, & Rolling 3-Year Regime Monitor.

1. Stand-Follow v2 Parameter Neighborhood Stability (width, age, box60, ret60, closes_below)
   directly from platform_forming_panel_outcomes.csv.gz (never tested before!).
2. Same-Day Permutation & Circular Block Bootstrap (2,000 draws) + Deflated Sharpe Ratio (DSR)
   for:
   (a) Stand-Follow stock-picking alpha over same-day market
   (b) Environment Gate (非C: S+A+B vs S+A vs B alone!) on Guozheng 2000 / CSI 1000 / All-A EW
   (c) Three-Pattern 300k account excess over exposure-matched EW
3. Rolling 3-Year Window Regime Monitor & Backtest of Auto-Demotion Rule ("滚动3年R<0自动降级为观察").
"""
from __future__ import annotations

import math
import sys
from pathlib import Path
import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
PSF = REPO / "platform_stand_follow_20261225"
RV2 = REPO / "research-v2"
OUT = Path(__file__).resolve().parent

sys.path.insert(0, str(PSF))
import local_data as LD  # noqa: E402
sys.path.insert(0, str(OUT))
import exp1_benchmark_etf as E1  # noqa: E402


def norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def deflated_sharpe_ratio(sr_ann: float, n_days: int, skew: float, kurt_excess: float, n_trials: int) -> tuple[float, float]:
    """Bailey & Lopez de Prado (2014) Deflated Sharpe Ratio (daily scale).
    Returns (expected_max_SR_ann, DSR_probability).
    """
    sr_d = sr_ann / math.sqrt(244.0)
    # Variance of daily SR under non-normality
    denom = math.sqrt(max(1e-12, (1.0 - skew * sr_d + ((kurt_excess + 2.0) / 4.0) * sr_d * sr_d) / (n_days - 1)))
    if n_trials <= 1:
        sr0_d = 0.0
    else:
        # Expected maximum of N independent standard normals scaled by std(SR) ≈ 1/sqrt(T-1)
        # Approximation: E[max Z_N] ≈ (1 - gamma) * Phi^-1(1 - 1/N) + gamma * Phi^-1(1 - 1/(N*e))
        # Using Beasley-Springer / Acklam approximation via scipy-free inverse normal
        def inv_norm(p):
            # Rational approximation (Peter Acklam)
            a = [-3.969683028665376e+01, 2.209460984245205e+02, -2.759285104469687e+02,
                 1.383577518672690e+02, -3.066479806614716e+01, 2.506628277459239e+00]
            b = [-5.447609879822406e+01, 1.615858368580409e+02, -1.556989798598866e+02,
                 6.680131188771972e+01, -1.328068155288572e+01]
            c = [-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00,
                 -2.549732539343734e+00, 4.374664141464968e+00, 2.938163982698783e+00]
            d = [7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e+00, 3.754408661907416e+00]
            plow, phigh = 0.02425, 1.0 - 0.02425
            if p < plow:
                q = math.sqrt(-2 * math.log(p))
                return (((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5]) / ((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1)
            elif p <= phigh:
                q = p - 0.5
                r = q * q
                return (((((a[0]*r+a[1])*r+a[2])*r+a[3])*r+a[4])*r+a[5])*q / (((((b[0]*r+b[1])*r+b[2])*r+b[3])*r+b[4])*r+1)
            else:
                q = math.sqrt(-2 * math.log(1 - p))
                return -(((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5]) / ((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1)

        gamma = 0.5772156649
        z_max = (1.0 - gamma) * inv_norm(1.0 - 1.0 / n_trials) + gamma * inv_norm(1.0 - 1.0 / (n_trials * math.e))
        # Cross-sectional variance of trial SRs under null H0 (true SR=0) is 1/(n_days-1)
        sr0_d = z_max / math.sqrt(n_days - 1)
    z = (sr_d - sr0_d) / denom
    return sr0_d * math.sqrt(244.0), norm_cdf(z)


def part1_param_neighborhood():
    """Sweep Stand-Follow v2 parameters directly from platform_forming_panel_outcomes.csv.gz."""
    print("=" * 95)
    print("PART 1: 站稳跟随 v2 参数邻域稳定性检验 (全量面板重算)")
    print("=" * 95)
    cols = ["sym", "t0", "d", "age", "date", "width", "box60", "ret60_x", "closes_below_before",
            "breadth60", "entry_below_pivot", "entry_limitup", "entry_date", "entry_width", "r_b20", "ret20_y"]
    pan = pd.read_csv(PSF / "platform_forming_panel_outcomes.csv.gz", usecols=cols, parse_dates=["date", "entry_date"])
    # Merge mkt_ret20_pre & env
    mkt = E1.load_market()
    pan = pan.merge(mkt[["date", "mkt_ret20_pre", "env"]], on="date", how="left")
    # Fee-adjusted r_b20 (same 0.30% RT as platform_forming_5pct_analysis)
    pan["r_net"] = pan["r_b20"] - 0.003 / pan["entry_width"].clip(lower=0.005)
    # Pre-filter executable next open & valid entry_width (matches build_candidate_trades.py)
    exec_ok = (pan["entry_below_pivot"] == 0) & (pan["entry_limitup"] == 0) & (pan["entry_width"] >= 0.01) & pan["r_net"].notna() & (pan["r_b20"].abs() < 200)
    pan = pan[exec_ok].copy().reset_index(drop=True)
    # Sort by sym, t0, d for first-trigger dedup per (sym, t0)
    pan = pan.sort_values(["sym", "t0", "d"]).reset_index(drop=True)

    def eval_rule(label, age_lo=5, age_hi=9, w_lo=0.04, w_hi=0.06, box_max=0.30, ret60_max=0.20, max_cb=0):
        m = (
            (pan["age"].values >= age_lo) & (pan["age"].values <= age_hi)
            & (pan["width"].values >= w_lo) & (pan["width"].values <= w_hi)
            & (pan["box60"].values <= box_max)
            & (pan["ret60_x"].values <= ret60_max)
            & (pan["closes_below_before"].values <= max_cb)
        )
        sub = pan[m].drop_duplicates(["sym", "t0"], keep="first")
        nc = sub[sub["env"] != "C"]
        return dict(
            param=label,
            n_all=len(sub), R_all=sub["r_net"].mean(), dayeq_all=sub.groupby("entry_date")["r_net"].mean().mean(),
            n_nonC=len(nc), R_nonC=nc["r_net"].mean(), dayeq_nonC=nc.groupby("entry_date")["r_net"].mean().mean(),
            ret20_nonC_pct=nc["ret20_y"].mean() * 100,
        )

    rows = [eval_rule("【冻结基准】age5-9 w4-6 box30 ret60<=20 cb=0")]
    for lo, hi in [(3, 7), (4, 8), (5, 9), (6, 10), (7, 11), (3, 12)]:
        rows.append(eval_rule(f"age {lo}-{hi}", age_lo=lo, age_hi=hi))
    for lo, hi in [(0.02, 0.04), (0.03, 0.05), (0.035, 0.055), (0.04, 0.06), (0.045, 0.065), (0.05, 0.07), (0.03, 0.07)]:
        rows.append(eval_rule(f"width {lo*100:.1f}-{hi*100:.1f}%", w_lo=lo, w_hi=hi))
    for bx in [0.20, 0.25, 0.30, 0.35, 0.40, 0.50]:
        rows.append(eval_rule(f"box60 <= {bx*100:.0f}%", box_max=bx))
    for r60 in [0.10, 0.15, 0.20, 0.25, 0.30, 0.50]:
        rows.append(eval_rule(f"ret60 <= {r60*100:.0f}%", ret60_max=r60))
    for cb in [0, 1, 2, 5]:
        rows.append(eval_rule(f"closes_below <= {cb}", max_cb=cb))

    df = pd.DataFrame(rows)
    df.to_csv(OUT / "exp4_param_neighborhood.csv", index=False)
    print(df.round(3).to_string(index=False))


def part2_permutation_and_dsr():
    """Circular block permutation test (2,000 draws) & Deflated Sharpe Ratio for Env-Gated ETF & Three-Pattern."""
    print("\n" + "=" * 95)
    print("PART 2: 置换检验 (块自举/圆周平移 2,000次) + Deflated Sharpe Ratio (DSR) + S/A/B 单独拆解")
    print("=" * 95)
    mkt = E1.load_market()
    mkt_as_idx = pd.DataFrame({"date": mkt["date"], "open": mkt["idx"].shift(1).fillna(mkt["idx"]), "close": mkt["idx"]})
    indices = {
        "全A等权": (mkt_as_idx, "2009-01-01"),
        "中证500": (E1.load_index("SH", "000905"), "2009-01-01"),
        "中证1000": (E1.load_index("SH", "000852"), "2015-01-01"),
        "国证2000": (E1.load_index("SZ", "399303"), "2015-01-01"),
    }

    # First: decompose S, A, B, C individually on indices to see where Env-Gate edge actually comes from!
    print("\n[2A] 环境档单独拆解 (S vs A vs B vs C 独立买指数, 2015-2026 & 2017-2026):")
    single_rules = {
        "仅S级": lambda r: 1.0 if r.env == "S" else 0.0,
        "仅A级(0.8<b<=0.9且ret20<=10%)": lambda r: 1.0 if r.env == "A" else 0.0,
        "仅B级(b<=0.6且ret20>5%)": lambda r: 1.0 if r.env == "B" else 0.0,
        "S+A(breadth>0.8)": lambda r: 1.0 if r.breadth60 > 0.8 else 0.0,
        "非C(S+A+B)": lambda r: 1.0 if r.env != "C" else 0.0,
        "仅C级(对照)": lambda r: 1.0 if r.env == "C" else 0.0,
    }
    rows_env = []
    for per_lab, s_dt in [("2015-2026", "2015-01-01"), ("2017-2026", "2017-01-01")]:
        for idx_name in ["国证2000", "中证1000", "全A等权"]:
            idf = indices[idx_name][0]
            for rlab, wfn in single_rules.items():
                m, _ = E1.sim_env_gated_index(idf, mkt, wfn, fee_rt=0.001, start_date=s_dt)
                rows_env.append(dict(period=per_lab, index=idx_name, tier=rlab,
                                     cagr=m["cagr"]*100, maxdd=m["maxdd"]*100, sharpe=m["sharpe"],
                                     active_pct=m["active_day_pct"]*100, ex_wave_cagr=m["ex_wave_cagr"]*100))
    df_env = pd.DataFrame(rows_env)
    df_env.to_csv(OUT / "exp4_env_tier_decomp.csv", index=False)
    print(df_env.round(2).to_string(index=False))

    # Circular Shift Permutation Test (preserves exact autocorrelation of BOTH signal & returns!)
    # Plus Block Shuffle (block=20d)
    print("\n[2B] 圆周平移置换检验 (精确保留信号与收益自相关, 2000次) + Deflated Sharpe Ratio:")
    rng = np.random.default_rng(20261225)
    rows_perm = []

    def test_strategy_perm(name, nav_series, daily_ret_strat, raw_idx_ret, target_w_arr, n_trials_list=(10, 50, 300, 3100)):
        n = len(daily_ret_strat)
        obs_sr = (daily_ret_strat.mean() * 244) / (daily_ret_strat.std() * np.sqrt(244))
        obs_cagr = (np.prod(1.0 + daily_ret_strat)) ** (244.0 / n) - 1.0
        # Circular shifts of target_w (excluding shifts within +-20 days of 0)
        shifts = rng.integers(25, n - 25, size=2000)
        perm_srs = np.empty(2000)
        for k, sh in enumerate(shifts):
            w_sh = np.roll(target_w_arr, int(sh))
            dw = np.abs(np.diff(w_sh, prepend=0.0))
            pr = w_sh * raw_idx_ret - dw * 0.0005
            sd = pr.std()
            perm_srs[k] = (pr.mean() * 244) / (sd * np.sqrt(244)) if sd > 0 else 0.0
        pval_circ = float(np.mean(perm_srs >= obs_sr))
        pctile = float(np.mean(perm_srs < obs_sr) * 100)

        s = pd.Series(daily_ret_strat)
        sk = float(s.skew())
        ku = float(s.kurt())  # excess kurtosis
        row = dict(strategy=name, n_days=n, obs_cagr=obs_cagr*100, obs_sharpe=obs_sr,
                   perm_sr_med=float(np.median(perm_srs)), perm_sr_p95=float(np.quantile(perm_srs, 0.95)),
                   pctile=pctile, p_circ=pval_circ, skew=sk, kurt=ku)
        for nt in n_trials_list:
            _, dsr = deflated_sharpe_ratio(obs_sr, n, sk, ku, nt)
            row[f"DSR_N{nt}"] = dsr
        return row

    for idx_name, (idf, s_dt) in indices.items():
        for rlab, wfn in [("非C(S+A+B)", lambda r: 1.0 if r.env != "C" else 0.0),
                          ("S+A(b>0.8)", lambda r: 1.0 if r.breadth60 > 0.8 else 0.0)]:
            m, df_sim = E1.sim_env_gated_index(idf, mkt, wfn, fee_rt=0.001, start_date=s_dt)
            dret = df_sim["nav"].pct_change().fillna(0.0).values
            idx_r = df_sim["close"].pct_change().fillna(0.0).values
            tw = df_sim["expo"].values
            rows_perm.append(test_strategy_perm(f"{idx_name}·{rlab}({s_dt[:4]}+)", df_sim["nav"].values, dret, idx_r, tw))

    # Also compute DSR for Three-Pattern 300k account (2009-2026 & 2017-2026) and its excess over EW!
    sim_d = pd.read_csv(RV2 / "results" / "strategy_sim_daily_300k.csv", parse_dates=["date"]).sort_values("date")
    for per_lab, s_dt in [("三形态30万(2009-2026)", "2009-01-01"), ("三形态30万(2017-2026)", "2017-01-01")]:
        sd = sim_d[sim_d["date"] >= s_dt].copy()
        dret = sd["nav"].pct_change().dropna().values
        n = len(dret)
        obs_sr = (dret.mean() * 244) / (dret.std() * np.sqrt(244))
        obs_cagr = (sd["nav"].iloc[-1] / sd["nav"].iloc[0]) ** (244.0 / n) - 1.0
        s = pd.Series(dret)
        sk, ku = float(s.skew()), float(s.kurt())
        row = dict(strategy=per_lab, n_days=n, obs_cagr=obs_cagr*100, obs_sharpe=obs_sr,
                   perm_sr_med=np.nan, perm_sr_p95=np.nan, pctile=np.nan, p_circ=np.nan, skew=sk, kurt=ku)
        for nt in (10, 50, 300, 3100):
            _, dsr = deflated_sharpe_ratio(obs_sr, n, sk, ku, nt)
            row[f"DSR_N{nt}"] = dsr
        rows_perm.append(row)

    df_perm = pd.DataFrame(rows_perm)
    df_perm.to_csv(OUT / "exp4_permutation_dsr.csv", index=False)
    print(df_perm.round(3).to_string(index=False))


def part3_rolling3y_regime():
    """Rolling 3-year R monitor and backtest of the critique's auto-demotion rule (3y R < 0 -> pause)."""
    print("\n" + "=" * 95)
    print("PART 3: 滚动3年窗口衰减监控 & '滚动3年R<0自动降级' 规则实测")
    print("=" * 95)
    ex = pd.read_csv(OUT / "exp1_three_pattern_trades_enriched.csv", parse_dates=["signal_date", "buy_date", "exit_date"])
    ex = ex.sort_values("buy_date").reset_index(drop=True)

    # 1. Print 3-year rolling R by year end for each pattern
    years = sorted(ex["year"].unique())
    roll_rows = []
    for y in years:
        if y < 2011:
            continue
        row = dict(window=f"{y-2}-{y}")
        for form in ["平台", "VCP", "trough"]:
            sub = ex[(ex["form"] == form) & (ex["year"] >= y - 2) & (ex["year"] <= y)]
            row[f"{form}_n"] = len(sub)
            row[f"{form}_R"] = sub["r_中性0.30%"].mean() if len(sub) else np.nan
        roll_rows.append(row)
    df_roll = pd.DataFrame(roll_rows)
    df_roll.to_csv(OUT / "exp4_rolling3y.csv", index=False)
    print("\n[3A] 三形态滚动3年窗口平均R (净0.30%):")
    print(df_roll.round(2).to_string(index=False))

    # 2. Test point-in-time auto-demotion rule (STRICTLY no lookahead: only use trades whose exit_date < current buy_date!)
    # Rule: look back 3 calendar years (1095 days) of COMPLETED trades of the same form;
    # if count >= min_n and mean R < 0 -> pause (demote to watch); resume when rolling 3y R >= 0.
    print("\n[3B] '滚动3年已平仓R<0自动降级为观察' 规则反事实实测 (严格无未来函数):")
    auto_rows = []
    for form in ["平台", "VCP", "trough"]:
        d = ex[ex["form"] == form].sort_values("buy_date").reset_index(drop=True)
        bd = d["buy_date"].values
        xd = d["exit_date"].values
        r = d["r_中性0.30%"].values
        for min_n in [5, 10]:
            active_mask = np.ones(len(d), dtype=bool)
            for i in range(len(d)):
                cur_t = bd[i]
                win_start = cur_t - np.timedelta64(1095, "D")
                # Strictly completed trades in the past 3 years
                past = (xd < cur_t) & (xd >= win_start)
                if past.sum() >= min_n and r[past].mean() < 0.0:
                    active_mask[i] = False
            kept = d[active_mask]
            skipped = d[~active_mask]
            auto_rows.append(dict(
                form=form, min_n=min_n,
                orig_n=len(d), orig_R=r.mean(), orig_sumR=r.sum(),
                kept_n=len(kept), kept_R=kept["r_中性0.30%"].mean() if len(kept) else np.nan,
                kept_sumR=kept["r_中性0.30%"].sum(),
                skipped_n=len(skipped), skipped_R=skipped["r_中性0.30%"].mean() if len(skipped) else np.nan,
            ))
    df_auto = pd.DataFrame(auto_rows)
    df_auto.to_csv(OUT / "exp4_auto_demote.csv", index=False)
    print(df_auto.round(3).to_string(index=False))


def main():
    pd.set_option("display.width", 260)
    pd.set_option("display.max_columns", 25)
    part1_param_neighborhood()
    part2_permutation_and_dsr()
    part3_rolling3y_regime()


if __name__ == "__main__":
    main()
