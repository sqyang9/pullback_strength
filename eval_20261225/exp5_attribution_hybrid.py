#!/usr/bin/env python3
"""Exp 5: Deep Attribution of Three-Pattern 300k Account & Hybrid (Env-Gated ETF + Three-Pattern) Test.

Answers two critical questions:
  1. Why did Three-Pattern 300k beat exposure-matched All-A EW by +6.0%/yr in 2017-2026
     when unweighted trade excess over Same-Sector was ~0%?
     -> Decompose by pattern PnL contribution, position-size weighting (1%/width), cap=5 selection,
        and check VCP's +2.36% same-sector alpha (with & without top 5% outliers!).
  2. What is the correlation between Three-Pattern 300k and Env-Gated ETF (非C 国证2000 / 中证1000),
     and what happens if you combine them (50/50 blend, or idle-cash ETF overlay in 非C)?
  3. Test applying the Critique's S/A/B/C env-gate & 5-loss throttling onto Three-Pattern 300k ledger.
"""
from __future__ import annotations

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


def main():
    pd.set_option("display.width", 260)
    pd.set_option("display.max_columns", 25)

    # -------------------------------------------------------------------------
    # 1. PnL & Alpha Attribution of strategy_sim_ledger_300k.csv
    # -------------------------------------------------------------------------
    print("=" * 95)
    print("PART 1: 三形态 30万实盘模拟账本拆解 (为何跑赢同仓位全A等权 +6%/年?)")
    print("=" * 95)
    led = pd.read_csv(RV2 / "results" / "strategy_sim_ledger_300k.csv", parse_dates=["signal_date", "buy_date", "exit_date"])
    ex = pd.read_csv(OUT / "exp1_three_pattern_trades_enriched.csv", parse_dates=["signal_date", "buy_date", "exit_date"])
    # Merge benchmark returns onto executed 300k trades
    taken = led[led["status"] == "成交"].copy()
    taken["year"] = taken["buy_date"].dt.year
    taken = taken.merge(
        ex[["sym", "form", "signal_date", "bm_同行业", "bm_全A等权", "bm_中证1000", "bm_国证2000", "env", "breadth60"]],
        on=["sym", "form", "signal_date"], how="left",
    )
    taken["ret_net"] = taken["pnl"] / taken["buy_notional"]
    taken["ex_ew"] = taken["ret_net"] - taken["bm_全A等权"]
    taken["ex_sec"] = taken["ret_net"] - taken["bm_同行业"]
    taken["ew_pnl_equiv"] = taken["buy_notional"] * taken["bm_全A等权"]
    taken["sec_pnl_equiv"] = taken["buy_notional"] * taken["bm_同行业"]

    rows = []
    for per_lab, pmask in [("2009-2026", np.ones(len(taken), bool)), ("2017-2026", (taken["year"] >= 2017).values)]:
        for form in ["全部", "平台", "VCP", "trough"]:
            m = pmask if form == "全部" else (pmask & (taken["form"] == form).values)
            d = taken[m]
            w = d["buy_notional"].values
            # Dollar-weighted vs equal-weighted return & excess
            dw_ret = d["pnl"].sum() / w.sum() * 100
            dw_ew = d["ew_pnl_equiv"].sum() / w.sum() * 100
            m_sec = d["bm_同行业"].notna()
            dw_sec = d.loc[m_sec, "sec_pnl_equiv"].sum() / d.loc[m_sec, "buy_notional"].sum() * 100 if m_sec.any() else np.nan
            dw_ret_sec = d.loc[m_sec, "pnl"].sum() / d.loc[m_sec, "buy_notional"].sum() * 100 if m_sec.any() else np.nan
            rows.append(dict(
                period=per_lab, form=form, n=len(d),
                avg_width_pct=d["width"].mean() * 100,
                avg_notional_k=d["buy_notional"].mean() / 1000,
                total_pnl_k=d["pnl"].sum() / 1000,
                avg_R_net=d["r_net"].mean(),
                ew_avg_ret=d["ret_net"].mean() * 100,
                ew_ex_ew=d["ex_ew"].mean() * 100,
                ew_ex_sec=d["ex_sec"].mean() * 100,
                dw_ret=dw_ret,
                dw_ex_ew=dw_ret - dw_ew,
                dw_ex_sec=dw_ret_sec - dw_sec,
            ))
    df_attr = pd.DataFrame(rows)
    df_attr.to_csv(OUT / "exp5_300k_attribution.csv", index=False)
    print(df_attr.round(2).to_string(index=False))

    # Check VCP 2017+ same-sector alpha with top 5% trimmed!
    print("\n[1B] 三形态 2017后 同行业超额收益 极端赢家敏感性 (去top5%后还剩多少?):")
    for form in ["平台", "VCP", "trough"]:
        d = ex[(ex["form"] == form) & (ex["year"] >= 2017)].copy()
        d["ex_sec"] = d["ret_net30"] - d["bm_同行业"]
        d["ex_ew"] = d["ret_net30"] - d["bm_全A等权"]
        ds = d.dropna(subset=["ex_sec"])
        q95_sec = ds["ex_sec"].quantile(0.95)
        q95_ew = d["ex_ew"].quantile(0.95)
        print(f"  {form:6s} n={len(ds):3d} | 同行业超额: 全部 {ds['ex_sec'].mean()*100:+.2f}%, 去top5% {ds[ds['ex_sec']<q95_sec]['ex_sec'].mean()*100:+.2f}%, 中位 {ds['ex_sec'].median()*100:+.2f}% | "
              f"全A超额: 全部 {d['ex_ew'].mean()*100:+.2f}%, 去top5% {d[d['ex_ew']<q95_ew]['ex_ew'].mean()*100:+.2f}%")

    # Check why executed (cap=5) vs skipped signals differed!
    print("\n[1C] 30万账户 cap=5 选中 vs 被仓位上限挡掉的信号对比 (2017后):")
    led17 = led[led["buy_date"].dt.year >= 2017]
    for st, g in led17.groupby("status"):
        print(f"  status={st:10s} n={len(g):3d} forms={g['form'].value_counts().to_dict()}")
    ex17 = ex[ex["year"] >= 2017].copy()
    taken_keys = set(zip(taken["sym"], taken["form"], taken["signal_date"]))
    ex17["in_300k"] = [k in taken_keys for k in zip(ex17["sym"], ex17["form"], ex17["signal_date"])]
    for flag, g in ex17.groupby("in_300k"):
        print(f"  in_300k={str(flag):5s} n={len(g):3d} R_net30={g['r_中性0.30%'].mean():+.3f} ret_net={g['ret_net30'].mean()*100:+.2f}% "
              f"ex_ew={(g['ret_net30']-g['bm_全A等权']).mean()*100:+.2f}% ex_sec={(g['ret_net30']-g['bm_同行业']).mean()*100:+.2f}%")

    # -------------------------------------------------------------------------
    # 2. Correlation & Hybrid Portfolio: Three-Pattern 300k + Env-Gated ETF
    # -------------------------------------------------------------------------
    print("\n" + "=" * 95)
    print("PART 2: 三形态30万账户 × 环境门控ETF (非C 国证2000/中证1000) 相关性与组合协同")
    print("=" * 95)
    mkt = E1.load_market()
    sim_d = pd.read_csv(RV2 / "results" / "strategy_sim_daily_300k.csv", parse_dates=["date"]).sort_values("date")
    sim_d["date"] = sim_d["date"].dt.normalize()

    gz2000 = E1.load_index("SZ", "399303")
    csi1000 = E1.load_index("SH", "000852")
    csi500 = E1.load_index("SH", "000905")

    hyb_rows = []
    for per_lab, s_dt, idx_map in [
        ("2015-2026", "2015-01-01", [("国证2000", gz2000), ("中证1000", csi1000), ("中证500", csi500)]),
        ("2017-2026", "2017-01-01", [("国证2000", gz2000), ("中证1000", csi1000), ("中证500", csi500)]),
    ]:
        sd = sim_d[sim_d["date"] >= s_dt].copy().reset_index(drop=True)
        sd["r_3p"] = sd["nav"].pct_change().fillna(0.0)
        m3 = E1.nav_metrics(sd["date"], sd["nav"].values, sd["exposure"].values)
        hyb_rows.append(dict(period=per_lab, portfolio="单做: 三形态30万账户", corr=1.0, **m3))

        for idx_name, idf in idx_map:
            _, df_etf = E1.sim_env_gated_index(idf, mkt, lambda r: 1.0 if r.env != "C" else 0.0, fee_rt=0.001, start_date=s_dt)
            df_etf["r_etf"] = df_etf["nav"].pct_change().fillna(0.0)
            mg = sd[["date", "r_3p", "exposure"]].merge(df_etf[["date", "r_etf", "expo"]], on="date", how="inner")
            corr = float(mg["r_3p"].corr(mg["r_etf"]))
            # Standalone ETF
            m_e = E1.nav_metrics(mg["date"], np.cumprod(1.0 + mg["r_etf"].values), mg["expo"].values)
            hyb_rows.append(dict(period=per_lab, portfolio=f"单做: 非C门控 {idx_name}(100%)", corr=corr, **m_e))
            # 50/50 daily rebalanced blend
            r_50 = 0.5 * mg["r_3p"].values + 0.5 * mg["r_etf"].values
            e_50 = 0.5 * mg["exposure"].values + 0.5 * mg["expo"].values
            m_50 = E1.nav_metrics(mg["date"], np.cumprod(1.0 + r_50), e_50)
            hyb_rows.append(dict(period=per_lab, portfolio=f"50/50组合: 三形态 + 非C {idx_name}", corr=corr, **m_50))
            # Idle-cash overlay: Three-pattern keeps its exact stock positions, idle cash (1 - exposure) goes into ETF when env != C!
            idle = np.clip(1.0 - mg["exposure"].shift(1).fillna(0.0).values, 0.0, 1.0)
            # Only put idle cash in when ETF is active (r_etf already has expo=0 in C, expo=1 in non-C!)
            # Add small extra turnover cost ~0.0005 * |d(idle*expo)|
            etf_w = idle * mg["expo"].values
            # raw index daily ret when expo==1 is approx r_etf (since expo is 0 or 1!)
            r_overlay = mg["r_3p"].values + idle * mg["r_etf"].values
            e_overlay = mg["exposure"].values + etf_w
            m_ov = E1.nav_metrics(mg["date"], np.cumprod(1.0 + r_overlay), e_overlay)
            hyb_rows.append(dict(period=per_lab, portfolio=f"闲置资金增强: 三形态 + 非C闲钱买{idx_name}", corr=corr, **m_ov))

    df_h = pd.DataFrame(hyb_rows)
    df_h.to_csv(OUT / "exp5_hybrid_portfolio.csv", index=False)
    sh = df_h.copy()
    for c in ["cagr", "maxdd", "ann_vol", "avg_expo"]:
        sh[c] = (sh[c] * 100).round(2)
    for c in ["final", "sharpe", "calmar", "corr"]:
        sh[c] = sh[c].round(2)
    print(sh[["period", "portfolio", "corr", "final", "cagr", "maxdd", "sharpe", "calmar", "avg_expo"]].to_string(index=False))


if __name__ == "__main__":
    main()
