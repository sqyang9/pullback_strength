#!/usr/bin/env python3
"""口径二全定量双引擎独立一键复现脚本（零外部行情库依赖，统一 0% 闲置现金口径）。

仅读取随库自带的 `systematic_k2/repro_data/*.csv`（拆分对齐真实 ETF 日线 + 全A宽度历史 + S1 个股卫星日净值）
并直接调用生产模块 `systematic_k2/k2_engine.py`（严格因果、零未来函数），第三方克隆仓库后即可直接运行：

    python -X utf8 -B systematic_k2/reproduce_k2.py

声明：
  1. 统一口径：所有策略与纸面净值账本均严格按 **0% 闲置现金收益** 核算（不含任何货币基金加成）。
  2. 2017–2026 为跨周期历史分段留出验证（非严格样本外）；真样本外自 2026-12-26 冻结日起前瞻累计。
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPRO_DIR = HERE / "repro_data"
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import k2_engine as K2  # noqa: E402


def load_repro_data() -> tuple[pd.DataFrame, dict[str, pd.DataFrame], pd.DataFrame]:
    mkt = pd.read_csv(REPRO_DIR / "market_breadth_history.csv")
    mkt["date"] = pd.to_datetime(mkt["date"]).dt.normalize()
    etfs = {}
    for code in ("510500", "512100", "510300"):
        df = pd.read_csv(REPRO_DIR / f"etf_{code}.csv")
        df["date"] = pd.to_datetime(df["date"]).dt.normalize()
        etfs[code] = df.sort_values("date").drop_duplicates("date").reset_index(drop=True)
    s1 = pd.read_csv(REPRO_DIR / "s1_stock_sleeve_nav.csv")
    s1["date"] = pd.to_datetime(s1["date"]).dt.normalize()
    s1 = s1.sort_values("date").drop_duplicates("date").reset_index(drop=True)
    return mkt, etfs, s1


def sim_single_etf(etf_df: pd.DataFrame, sig_df: pd.DataFrame, w_col: str, fee_rt: float = 0.001) -> pd.DataFrame:
    """Strictly causal T-close signal -> T+1 open rebalance simulation (0% idle cash yield)."""
    m = etf_df.merge(sig_df[["date", w_col]], on="date", how="inner").sort_values("date").reset_index(drop=True)
    o = m["open"].values.astype(float)
    c = m["close"].values.astype(float)
    tgt = m[w_col].shift(1).fillna(0.0).values.astype(float)

    n = len(m)
    nav = np.ones(n, dtype=float)
    turn = np.zeros(n, dtype=float)
    cur_w = 0.0
    for i in range(1, n):
        r_on = o[i] / c[i - 1] - 1.0
        r_id = c[i] / o[i] - 1.0
        n_open = nav[i - 1] * (1.0 + cur_w * r_on)
        dw = abs(tgt[i] - cur_w)
        n_reb = n_open * (1.0 - dw * (fee_rt / 2.0))
        nav[i] = n_reb * (1.0 + tgt[i] * r_id)
        turn[i] = dw
        cur_w = tgt[i]
    return pd.DataFrame({"date": m["date"], "nav": nav, "w": tgt, "turn": turn, "close": c})


def sim_blend_500_1000(etfs: dict[str, pd.DataFrame], sig_df: pd.DataFrame,
                       w_col: str, fee_rt: float = 0.001) -> pd.DataFrame:
    s5 = sim_single_etf(etfs["510500"], sig_df, w_col, fee_rt=fee_rt)
    s10 = sim_single_etf(etfs["512100"], sig_df, w_col, fee_rt=fee_rt)
    mg = s5[["date", "nav", "w", "turn"]].merge(
        s10[["date", "nav", "turn"]], on="date", how="inner", suffixes=("_5", "_10")
    ).sort_values("date").reset_index(drop=True)
    r5 = mg["nav_5"].pct_change().fillna(0.0).values
    r10 = mg["nav_10"].pct_change().fillna(0.0).values
    mg["ret"] = 0.5 * r5 + 0.5 * r10
    mg["nav"] = np.cumprod(1.0 + mg["ret"].values)
    mg["turn"] = 0.5 * mg["turn_5"] + 0.5 * mg["turn_10"]
    return mg[["date", "nav", "ret", "w", "turn"]]


def sim_dual_50_50(etf_df: pd.DataFrame, s1_df: pd.DataFrame, s1_col: str = "nav_s1_30") -> tuple[pd.DataFrame, float]:
    """50/50 Dual-Engine strictly at 0% idle cash yield (daily rebalanced sleeves)."""
    s1 = s1_df[["date", s1_col, "exposure_s1"]].copy()
    s1["r_s"] = s1[s1_col].pct_change().fillna(0.0)
    mg = etf_df[["date", "ret", "w", "turn"]].rename(columns={"ret": "r_c", "w": "w_c"}).merge(
        s1[["date", "r_s", "exposure_s1"]], on="date", how="inner"
    ).sort_values("date").reset_index(drop=True)
    mg["ret"] = 0.5 * mg["r_c"] + 0.5 * mg["r_s"]
    mg["nav"] = np.cumprod(1.0 + mg["ret"].values)
    mg["w"] = 0.5 * mg["w_c"] + 0.5 * mg["exposure_s1"]
    sub17 = mg[mg["date"] >= pd.Timestamp("2017-01-01")]
    corr17 = float(np.corrcoef(sub17["r_c"].values, sub17["r_s"].values)[0, 1])
    return mg[["date", "nav", "ret", "w", "turn"]], corr17


def metrics(df: pd.DataFrame, start: str) -> dict[str, float]:
    sub = df[df["date"] >= pd.Timestamp(start)].reset_index(drop=True)
    nav = sub["nav"].values / sub["nav"].values[0]
    ret = pd.Series(nav).pct_change().fillna(0.0).values
    yrs = (sub["date"].iloc[-1] - sub["date"].iloc[0]).days / 365.25
    cagr = (nav[-1] ** (1.0 / yrs) - 1.0) * 100.0 if yrs > 0 else 0.0
    peak = np.maximum.accumulate(nav)
    maxdd = float(np.min(nav / peak - 1.0) * 100.0)
    sd = float(np.std(ret, ddof=1))
    sharpe = (float(np.mean(ret)) * 244.0) / (sd * np.sqrt(244.0)) if sd > 0 else 0.0
    ow_turn = float(sub["turn"].sum() / yrs) if yrs > 0 else 0.0
    sw_yr = float((sub["turn"] > 1e-6).sum() / yrs) if yrs > 0 else 0.0
    expo = float(sub["w"].mean() * 100.0)
    return dict(cagr=cagr, maxdd=maxdd, sharpe=sharpe, turn=ow_turn, sw_yr=sw_yr, expo=expo, n_days=len(sub))


def circular_shift_p(sim_df: pd.DataFrame, start: str, fee_rt: float = 0.001, n_draws: int = 2000) -> tuple[float, float]:
    sub = sim_df[sim_df["date"] >= pd.Timestamp(start)].reset_index(drop=True)
    dret = sub["nav"].pct_change().fillna(0.0).values
    raw_r = sub["close"].pct_change().fillna(0.0).values
    tw = sub["w"].values
    n = len(sub)
    obs_sr = (dret.mean() * 244.0) / (dret.std(ddof=1) * np.sqrt(244.0))
    rng = np.random.default_rng(20261226)
    shifts = rng.integers(25, n - 25, size=n_draws)
    psrs = np.empty(n_draws, dtype=float)
    for k, sh in enumerate(shifts):
        w_sh = np.roll(tw, int(sh))
        dw = np.abs(np.diff(w_sh, prepend=0.0))
        pr = w_sh * raw_r - dw * (fee_rt / 2.0)
        sd = pr.std(ddof=1)
        psrs[k] = (pr.mean() * 244.0) / (sd * np.sqrt(244.0)) if sd > 0 else 0.0
    return float(obs_sr), float(np.mean(psrs >= obs_sr))


def main() -> None:
    mkt, etfs, s1 = load_repro_data()
    sig = K2.compute_macro_signals(mkt)
    sig["w_bh"] = 1.0

    etf_core_10 = sim_blend_500_1000(etfs, sig, "w_core", fee_rt=0.001)
    etf_core_20 = sim_blend_500_1000(etfs, sig, "w_core", fee_rt=0.002)
    etf_db_10 = sim_blend_500_1000(etfs, sig, "w_core_db", fee_rt=0.001)
    etf_nonc_10 = sim_blend_500_1000(etfs, sig, "w_nonc", fee_rt=0.001)
    etf_bh_eq = sim_blend_500_1000(etfs, sig, "w_bh", fee_rt=0.0)
    etf_300 = sim_single_etf(etfs["510300"], sig, "w_bh", fee_rt=0.0)

    dual_core_norm, corr_cs = sim_dual_50_50(etf_core_10, s1, "nav_s1_30")
    dual_core_pess, _ = sim_dual_50_50(etf_core_20, s1, "nav_s1_60")
    dual_db_norm, corr_ds = sim_dual_50_50(etf_db_10, s1, "nav_s1_30")
    dual_nonc_norm, corr_ns = sim_dual_50_50(etf_nonc_10, s1, "nav_s1_30")

    print("=" * 106)
    print(f"口径二全定量双引擎独立复现 ({K2.ENGINE_VERSION}) · 统一口径：严格 0% 闲置现金收益")
    print(f"数据区间: market={mkt['date'].min().date()}~{mkt['date'].max().date()} | 510500={len(etfs['510500'])}日 | 512100={len(etfs['512100'])}日 | S1={len(s1)}日")
    print(f"双引擎日收益相关性(2017-2026): Core-Smooth×S1={corr_cs:.3f} | Shadow-DB×S1={corr_ds:.3f} | Shadow-NonC×S1={corr_ns:.3f}")
    print("⚠️ 声明: 2017–2026 为历史分段留出验证(非严格样本外)；真样本外自 2026-12-26 冻结起算。")
    print("=" * 106)

    print("\n[1] 全表统一口径对比 (0% 闲置现金收益, 真实拆分复权 510500+512100 + 冻结三形态 S1)")
    hdr = f"{'组合 / 基准':38s} | {'17-26年化':>8s} {'回撤':>7s} {'夏普':>5s} {'均仓':>5s} | {'21-26年化':>8s} {'回撤':>7s} {'夏普':>5s} | {'ETF换手':>7s} {'次/年':>5s}"
    print(hdr)
    print("-" * len(hdr))
    for label, df_x in [
        ("纯ETF · v1.0 Core-Smooth (0.10%费)", etf_core_10),
        ("纯ETF · Shadow-Deadband (0.10%费)", etf_db_10),
        ("纯ETF · Shadow-NonC (0.10%费)", etf_nonc_10),
        ("50/50双引擎 · v1.0+S1 (正常摩擦)", dual_core_norm),
        ("50/50双引擎 · v1.0+S1 (悲观双倍摩擦)", dual_core_pess),
        ("50/50双引擎 · Shadow-DB+S1 (正常摩擦)", dual_db_norm),
        ("50/50双引擎 · Shadow-NonC+S1 (正常摩擦)", dual_nonc_norm),
        ("基准: 510500+512100 等权持有", etf_bh_eq),
        ("基准: 510300 沪深300ETF 持有", etf_300),
    ]:
        m17 = metrics(df_x, "2017-01-01")
        m21 = metrics(df_x, "2021-01-01")
        print(
            f"{label:38s} | {m17['cagr']:+7.2f}% {m17['maxdd']:6.2f}% {m17['sharpe']:5.2f} {m17['expo']:4.1f}% | "
            f"{m21['cagr']:+7.2f}% {m21['maxdd']:6.2f}% {m21['sharpe']:5.2f} | {m17['turn']:6.1f}x {m17['sw_yr']:5.1f}"
        )

    print("\n[2] ETF 换手与费用敏感性 (2017-2026 真实 510500+512100 等权, 0% 现金)")
    print(f"{'往返费用':>8s} | {'v1.0 年化 / 回撤 / 夏普':^28s} | {'Shadow-DB 年化 / 回撤 / 夏普':^30s}")
    print("-" * 74)
    for fee in (0.0005, 0.001, 0.002, 0.003, 0.004):
        mc = metrics(sim_blend_500_1000(etfs, sig, "w_core", fee_rt=fee), "2017-01-01")
        md = metrics(sim_blend_500_1000(etfs, sig, "w_core_db", fee_rt=fee), "2017-01-01")
        print(
            f"{fee*100:7.2f}% | {mc['cagr']:+7.2f}% / {mc['maxdd']:6.2f}% / {mc['sharpe']:4.2f}   | "
            f"{md['cagr']:+7.2f}% / {md['maxdd']:6.2f}% / {md['sharpe']:4.2f}"
        )

    print("\n[3] 2,000 次圆周平移置换检验 (2017-2026, 往返费 0.10%)")
    for code, name in [("510500", "中证500ETF"), ("512100", "中证1000ETF")]:
        sr_c, p_c = circular_shift_p(sim_single_etf(etfs[code], sig, "w_core", 0.001), "2017-01-01", 0.001)
        sr_d, p_d = circular_shift_p(sim_single_etf(etfs[code], sig, "w_core_db", 0.001), "2017-01-01", 0.001)
        print(f"  {code} {name}: v1.0 Sharpe={sr_c:.2f} (p={p_c:.4f}) | Shadow-DB Sharpe={sr_d:.2f} (p={p_d:.4f})")


if __name__ == "__main__":
    main()
