#!/usr/bin/env python3
"""口径二（全定量双引擎）核心模块 — 冻结规则、零未来函数、可审计账本。

设计原则（不改任何口径一冻结信号定义 signals.py，不改 v1.0 冻结主规则）：
  Engine 1 · ETF 核心仓（默认 50% 资金，可选 100% 纯 ETF 模式）：
    - 标的：510500（中证500ETF，50%）+ 512100（中证1000ETF，50%）；闲置现金配 511880 货币ETF/逆回购。
    - 主信号（v1.0 Core-Smooth · 冻结不改参）：
        在全市场站上 MA60 占比 breadth60 上，分别对 MA5 / MA10 / MA20 计算迟滞扩张状态：
        * 若 breadth60 > 0.80 -> 状态=1（强尾风）
        * 若当前状态=0 且 breadth60 > MA_k + 0.01 -> 切换为 1
        * 若当前状态=1 且 已持有>=2日 且 breadth60 < MA_k - 0.01 -> 切换为 0
        取三周期等权均值 W_core ∈ {0%, 33.3%, 66.7%, 100%}。
    - 影子对照 ①（Shadow-Deadband，调仓死区 |Δw| ≥ 50%）：
        跳过单档 33.3% 琐碎抖动，仅在 |w_core - w_cur| >= 0.50 时调仓；不改 v1.0 主仓，仅并行记账对照。
    - 影子对照 ②（Shadow-NonC，低仓狙击版）：
        breadth60 > 0.80 OR (breadth60 <= 0.60 且 全A等权20日涨幅 > 5%) -> 100%，否则 0%。
    - 执行：T 日收盘计算信号 -> T+1 开盘按实际开盘价重算 100 股整手调仓。

  Engine 2 · 三形态个股卫星仓（默认 50% 资金，复用冻结 scan_result.json）：
    - 信号源：直接读取当日 research-v2/local_runs/<cut>_*/scan_result.json 的冻结三形态新确认信号。
    - 风控层：同时持仓上限 cap=5，持仓同行业限 1 只（强制以 01_data/stock_sector.parquet 校验纠偏）。
    - 自动退出巡检：每日按本地 kdata + QFQ 刷新在途持仓最高收盘价，计算冻结保护线
      protect = max(stop_price, 0.85 * highest_close) 与持仓交易日数（满 60 日到期），自动生成明日退出清单。
    - 定仓：单笔计划风险 = 卫星仓净值 × 1%，股数 = floor(计划风险 / (开盘价 - 止损价) / 100) × 100。

  审计防漏跑：
    - settle_paper_nav 基于真实 ETF 交易日序列逐日结算；一旦发现漏跑交易日（gap_days > 0），
      显式写入 gap_days / gap_alert 告警，并按漏跑前持仓权重逐日补结中间行情，绝不静默吞掉中间涨跌幅。

本模块为纯函数 + 显式路径 I/O，不触碰任何口径一文件。
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import re
import sys
import tempfile
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

ENGINE_VERSION = "k2_v1.0_frozen_20261226"
DEADBAND_THRESHOLD = 0.50

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
RUNS_DIR = REPO / "research-v2" / "local_runs"
QFQ_DIR = RUNS_DIR / "qfq"
DAILY_DIR = REPO / "research-v2" / "daily"
DATA01_DIR = REPO / "01_data"
KDATA_DAY = REPO.parents[1] / "kdata" / "parquet" / "day" / "none"
LEDGER_DIR = HERE / "ledger"
REPORTS_DIR = HERE / "reports"

ETF_CORE_LIST = [
    ("SH", "510500", "中证500ETF", 0.50),
    ("SH", "512100", "中证1000ETF", 0.50),
]
ETF_BENCH_LIST = [
    ("SH", "510300", "沪深300ETF"),
    ("SH", "510500", "中证500ETF"),
    ("SH", "512100", "中证1000ETF"),
]


def engine_sha256() -> str:
    """Return full SHA256 of this frozen engine file for tamper-evident ledger auditing."""
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def normalize_sym(raw: str) -> str:
    """Normalize ticker string ('600001' / 'SH600001' / 'sh600001') to canonical 'sh600001'/'sz000001'."""
    s = str(raw or "").strip().lower()
    if re.fullmatch(r"(sh|sz)\d{6}", s):
        return s
    m = re.fullmatch(r"(\d{6})", s)
    if m:
        code = m.group(1)
        mkt = "sh" if code.startswith(("5", "6", "9")) else "sz"
        return f"{mkt}{code}"
    return s


def latest_run_dir(runs_dir: Path = RUNS_DIR) -> Path:
    cands = []
    if runs_dir.exists():
        for p in runs_dir.iterdir():
            if p.is_dir() and re.match(r"^\d{4}-\d{2}-\d{2}_", p.name):
                if (p / "market.csv").is_file() and (p / "scan_result.json").is_file():
                    cands.append(p)
    if not cands:
        raise FileNotFoundError(f"未找到包含 market.csv 和 scan_result.json 的运行目录: {runs_dir}")
    return sorted(cands, key=lambda p: p.name)[-1]


def hysteresis_ma_state(b: np.ndarray, b_ma: np.ndarray,
                        hi_thr: float = 0.80, band: float = 0.01, min_hold: int = 2) -> np.ndarray:
    """Strictly causal stateful hysteresis indicator (uses only index <= i)."""
    n = len(b)
    out = np.zeros(n, dtype=float)
    state = 0
    hold = 0
    for i in range(n):
        if not (np.isfinite(b[i]) and np.isfinite(b_ma[i])):
            state = 0
            hold = 0
            continue
        if b[i] > hi_thr:
            state = 1
            hold = hold + 1 if state else 1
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


def step_deadband_weight(cur_w: float, tgt_w: float, threshold: float = DEADBAND_THRESHOLD) -> float:
    """Pure rebalance deadband: only trade when |tgt_w - cur_w| >= threshold (skips trivial 1/3 oscillations)."""
    if not np.isfinite(tgt_w):
        return float(cur_w)
    if abs(float(tgt_w) - float(cur_w)) >= threshold - 1e-9:
        return float(tgt_w)
    return float(cur_w)


def apply_deadband_series(w: np.ndarray, threshold: float = DEADBAND_THRESHOLD) -> np.ndarray:
    """Strictly causal deadband filter over a target weight series (starts at cur=0.0)."""
    out = np.zeros(len(w), dtype=float)
    cur = 0.0
    for i in range(len(w)):
        cur = step_deadband_weight(cur, float(w[i]), threshold=threshold)
        out[i] = cur
    return out


def compute_macro_signals(mkt_df: pd.DataFrame) -> pd.DataFrame:
    """Compute strictly causal daily macro ETF signals on market.csv DataFrame.

    Required columns: date, breadth60, idx.
    Returns DataFrame with:
      b_ma5, b_ma10, b_ma20, r20, s5, s10, s20, w_core, w_core_db, w_nonc, env_tier
    """
    df = mkt_df.copy()
    df["date"] = pd.to_datetime(df["date"]).dt.normalize()
    df = df.sort_values("date").drop_duplicates("date", keep="last").reset_index(drop=True)

    b = df["breadth60"].astype(float).values
    df["b_ma5"] = df["breadth60"].rolling(5).mean()
    df["b_ma10"] = df["breadth60"].rolling(10).mean()
    df["b_ma20"] = df["breadth60"].rolling(20).mean()
    df["r20"] = df["idx"].astype(float) / df["idx"].astype(float).shift(20) - 1.0

    df["s5"] = hysteresis_ma_state(b, df["b_ma5"].values, hi_thr=0.80, band=0.01, min_hold=2)
    df["s10"] = hysteresis_ma_state(b, df["b_ma10"].values, hi_thr=0.80, band=0.01, min_hold=2)
    df["s20"] = hysteresis_ma_state(b, df["b_ma20"].values, hi_thr=0.80, band=0.01, min_hold=2)
    df["w_core"] = (df["s5"] + df["s10"] + df["s20"]) / 3.0
    df["w_core_db"] = apply_deadband_series(df["w_core"].values, threshold=DEADBAND_THRESHOLD)

    r20 = df["r20"].values
    nonc = (b > 0.80) | ((b <= 0.60) & np.isfinite(r20) & (r20 > 0.05))
    df["w_nonc"] = np.where(np.isfinite(b) & nonc, 1.0, 0.0)

    def _tier(row) -> str:
        bv, rv = row.breadth60, row.r20
        if not np.isfinite(bv):
            return "C"
        if bv > 0.90 or (bv > 0.80 and np.isfinite(rv) and rv > 0.10):
            return "S"
        if bv > 0.80:
            return "A"
        if bv <= 0.60 and np.isfinite(rv) and rv > 0.05:
            return "B"
        return "C"

    df["env_tier"] = [_tier(r) for r in df.itertuples()]
    return df


def load_etf_history_up_to(mkt_code: str, code: str, cut: str,
                           kdata_day: Path = KDATA_DAY, tail_days: int = 120) -> pd.DataFrame | None:
    """Load ETF daily OHLC history up to `cut` (with exact prev_close for multi-day gap settlement)."""
    fp = kdata_day / mkt_code / f"{code}.parquet"
    if not fp.is_file():
        return None
    df = pd.read_parquet(fp, columns=["datetime", "open", "high", "low", "close"])
    df = df.rename(columns={"datetime": "date"})
    df["date"] = pd.to_datetime(df["date"]).dt.normalize()
    df = df[df["date"] <= pd.Timestamp(cut)].sort_values("date").drop_duplicates("date").reset_index(drop=True)
    if df.empty:
        return None
    df["prev_close"] = df["close"].shift(1).fillna(df["open"])
    df["date_str"] = df["date"].dt.strftime("%Y-%m-%d")
    if tail_days and len(df) > tail_days:
        df = df.iloc[-tail_days:].reset_index(drop=True)
    return df[["date_str", "open", "high", "low", "close", "prev_close"]]


def load_etf_bar_on_or_before(mkt_code: str, code: str, cut: str, kdata_day: Path = KDATA_DAY) -> dict[str, Any] | None:
    """Read latest ETF OHLC on or before cut date (with previous trading day close)."""
    df = load_etf_history_up_to(mkt_code, code, cut, kdata_day=kdata_day, tail_days=5)
    if df is None or df.empty:
        return None
    last = df.iloc[-1]
    return dict(
        symbol=f"{mkt_code.lower()}{code}",
        date=str(last["date_str"]),
        open=float(last["open"]),
        close=float(last["close"]),
        prev_close=float(last["prev_close"]),
    )


def load_stock_sector_map(data01_dir: Path = DATA01_DIR) -> dict[str, tuple[str, str]]:
    """Return sym -> (sector_code, sector_name)."""
    fp = data01_dir / "stock_sector.parquet"
    if not fp.is_file():
        return {}
    df = pd.read_parquet(fp, columns=["code", "market", "sector", "sector_name"])
    out = {}
    for r in df.itertuples():
        sym = f"{str(r.market).lower()}{str(r.code).zfill(6)}"
        out[sym] = (str(r.sector), str(r.sector_name))
    return out


def compute_etf_orders(etf_sleeve_capital: float, target_w: float,
                       etf_prices: dict[str, float],
                       prev_w: float | None = None) -> list[dict[str, Any]]:
    """Compute exact 100-share lot targets and estimated delta vs previous executed weight."""
    orders = []
    for mkt_c, code, name, sub_w in ETF_CORE_LIST:
        sym = f"{mkt_c.lower()}{code}"
        px = etf_prices.get(sym, np.nan)
        alloc_w = target_w * sub_w
        target_amt = etf_sleeve_capital * alloc_w
        if np.isfinite(px) and px > 0 and target_amt > 0:
            lots = int(math.floor((target_amt / px) / 100.0) * 100)
            actual_amt = lots * px
        else:
            lots = 0
            actual_amt = 0.0

        prev_alloc_w = (prev_w * sub_w) if prev_w is not None else None
        if prev_alloc_w is not None and np.isfinite(px) and px > 0:
            prev_lots = int(math.floor((etf_sleeve_capital * prev_alloc_w / px) / 100.0) * 100)
            delta_lots = lots - prev_lots
            delta_w_pct = round((alloc_w - prev_alloc_w) * 100.0, 2)
            if delta_lots > 0:
                rebal_action = "建仓" if prev_lots == 0 else "加仓"
            elif delta_lots < 0:
                rebal_action = "清仓" if lots == 0 else "减仓"
            else:
                rebal_action = "维持不动"
        else:
            prev_lots = None
            delta_lots = None
            delta_w_pct = None
            rebal_action = "目标仓位" if lots > 0 else "空仓观望"

        orders.append(dict(
            sym=sym, code=code, name=name,
            sleeve_weight_pct=round(alloc_w * 100.0, 2),
            prev_weight_pct=round(prev_alloc_w * 100.0, 2) if prev_alloc_w is not None else None,
            delta_weight_pct=delta_w_pct,
            ref_close=round(px, 4) if np.isfinite(px) else None,
            target_amt=round(target_amt, 2),
            target_shares=lots,
            est_prev_shares=prev_lots,
            est_delta_shares=delta_lots,
            rebal_action=rebal_action,
            est_amt=round(actual_amt, 2),
        ))
    return orders


# ---------------------------------------------------------------------------
# Engine 2: Open-Position Validation, Auto Exit Checklist & New Candidates
# ---------------------------------------------------------------------------
def validate_and_enrich_positions(open_positions: list[dict[str, Any]],
                                  sector_map: dict[str, tuple[str, str]]) -> tuple[list[dict[str, Any]], list[str]]:
    """Enforce authoritative sector lookup from stock_sector.parquet so manual CSV typos never break dedup."""
    enriched: list[dict[str, Any]] = []
    warnings: list[str] = []
    seen_syms: set[str] = set()

    for idx, raw in enumerate(open_positions, 1):
        p = dict(raw)
        sym = normalize_sym(p.get("sym", ""))
        name = str(p.get("name", "")).strip()
        p["sym"] = sym
        if not re.fullmatch(r"(sh|sz)\d{6}", sym):
            warnings.append(f"持仓台账第 {idx} 行代码格式异常: '{raw.get('sym', '')}'，请改为 shXXXXXX/szXXXXXX")
        if sym in seen_syms:
            warnings.append(f"持仓台账存在重复在途标的: {sym}({name})，请合并或关闭旧持仓行")
        seen_syms.add(sym)

        raw_sec = str(p.get("sector", "")).strip()
        raw_sec_name = str(p.get("sector_name", "")).strip()
        if sym in sector_map:
            auth_sec, auth_name = sector_map[sym]
            if raw_sec and raw_sec != "UNKNOWN" and raw_sec != auth_sec:
                warnings.append(
                    f"持仓 {sym}({name}) 手工行业 '{raw_sec}({raw_sec_name})' 与权威表不符，"
                    f"已自动纠偏为 '{auth_sec}({auth_name})' 以保护行业限1去重"
                )
            p["sector"] = auth_sec
            p["sector_name"] = auth_name
        else:
            p["sector"] = raw_sec if raw_sec else "UNKNOWN"
            p["sector_name"] = raw_sec_name if raw_sec_name else "未知行业"
            if sector_map:
                warnings.append(f"持仓 {sym}({name}) 未在 stock_sector.parquet 中找到行业映射，请人工核查行业去重")

        # Validate required numeric/date fields
        bd = str(p.get("buy_date", "")).strip()[:10]
        if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", bd):
            warnings.append(f"持仓 {sym}({name}) buy_date='{bd}' 格式无效，无法精确计算60日到期与最高收盘价")
        p["buy_date"] = bd
        for fld in ("entry_price", "stop_price"):
            try:
                v = float(p.get(fld, ""))
                if not (np.isfinite(v) and v > 0):
                    raise ValueError
            except (TypeError, ValueError):
                warnings.append(f"持仓 {sym}({name}) 缺少有效 {fld}='{p.get(fld, '')}'")
        enriched.append(p)
    return enriched, warnings


def _load_stock_bars_with_qfq(sym: str, cut: str, kdata_day: Path = KDATA_DAY,
                              qfq_dir: Path = QFQ_DIR) -> tuple[pd.DataFrame | None, dict[str, float]]:
    """Load stock daily OHLC up to `cut` with optional cached Sina QFQ factors (returns df, factor_map)."""
    if not re.fullmatch(r"(sh|sz)\d{6}", sym):
        return None, {}
    fp = kdata_day / sym[:2].upper() / f"{sym[2:]}.parquet"
    if not fp.is_file():
        return None, {}
    raw = pd.read_parquet(fp, columns=["datetime", "open", "high", "low", "close", "volume"])
    raw = raw.rename(columns={"datetime": "day"})
    raw["day"] = pd.to_datetime(raw["day"]).dt.normalize()
    raw = raw[(raw["day"] <= pd.Timestamp(cut)) & (raw["volume"] > 0)].sort_values("day").drop_duplicates("day").reset_index(drop=True)
    if raw.empty:
        return None, {}

    fmap: dict[str, float] = {}
    qfq_p = qfq_dir / f"{sym}.json"
    if qfq_p.is_file():
        try:
            if str(DAILY_DIR) not in sys.path:
                sys.path.insert(0, str(DAILY_DIR))
            import signals as S  # noqa: E402
            rows = json.loads(qfq_p.read_text(encoding="utf8")).get("rows") or []
            if rows:
                qdf = S.qfq_df(raw, rows, min_bars=1)
                if qdf is not None and not qdf.empty:
                    scale = float(raw["close"].iloc[-1]) / float(qdf["close"].iloc[-1])
                    if np.isfinite(scale) and scale > 0:
                        for c in ("open", "high", "low", "close"):
                            qdf[c] = qdf[c] * scale
                    # Record effective qfq/raw price ratio per date for buy-date ex-div detection
                    merged_ratio = qdf["close"].values / raw["close"].values
                    fmap = {str(d.date()): float(r) for d, r in zip(qdf["date"], merged_ratio) if np.isfinite(r) and r > 0}
                    qdf["prev_close"] = qdf["close"].shift(1).fillna(qdf["open"])
                    return qdf[["date", "open", "high", "low", "close", "prev_close"]].reset_index(drop=True), fmap
        except Exception:
            pass

    df = raw.rename(columns={"day": "date"})
    df["prev_close"] = df["close"].shift(1).fillna(df["open"])
    return df[["date", "open", "high", "low", "close", "prev_close"]].reset_index(drop=True), fmap


def evaluate_open_stock_exits(
    open_positions: list[dict[str, Any]],
    cut: str,
    kdata_day: Path = KDATA_DAY,
    qfq_dir: Path = QFQ_DIR,
    price_loader: Callable[[str, str], tuple[pd.DataFrame | None, dict[str, float]]] | None = None,
) -> list[dict[str, Any]]:
    """Automatically evaluate frozen exit rules for every open satellite stock position on `cut`.

    Frozen exit rules (T+1 open execution):
      1. protect_line = max(stop_price, 0.85 * highest_close_since_buy)
         - If low <= protect_line or close <= protect_line -> 明日开盘卖出
      2. holding_days >= 60 trading days -> 明日开盘卖出 (满60日到期)
      3. Otherwise -> 继续持有 (with optional shadow 20d MFE<5% notice for trough)
    """
    loader = price_loader if price_loader is not None else (lambda s, c: _load_stock_bars_with_qfq(s, c, kdata_day, qfq_dir))
    results: list[dict[str, Any]] = []

    for p in open_positions:
        sym = p["sym"]
        name = str(p.get("name", "")).strip()
        form = str(p.get("form", "")).strip()
        buy_date = str(p.get("buy_date", "")).strip()[:10]
        sec_code = str(p.get("sector", "UNKNOWN"))
        sec_name = str(p.get("sector_name", "未知行业"))
        try:
            shares = int(float(p.get("shares", 0) or 0))
        except (TypeError, ValueError):
            shares = 0

        try:
            entry_px = float(p.get("entry_price", np.nan))
            stop_px = float(p.get("stop_price", np.nan))
        except (TypeError, ValueError):
            entry_px, stop_px = np.nan, np.nan
        try:
            rec_hc = float(p.get("highest_close", np.nan))
        except (TypeError, ValueError):
            rec_hc = np.nan

        if not (np.isfinite(entry_px) and entry_px > 0 and np.isfinite(stop_px) and stop_px > 0 and re.fullmatch(r"\d{4}-\d{2}-\d{2}", buy_date)):
            results.append(dict(
                sym=sym, name=name, form=form, sector=sec_code, sector_name=sec_name,
                buy_date=buy_date, shares=shares, holding_days=None,
                entry_price=entry_px if np.isfinite(entry_px) else None,
                stop_price=stop_px if np.isfinite(stop_px) else None,
                highest_close=None, protect_line=None, cur_close=None, cur_low=None,
                pnl_pct=None, exit_action="待核验", exit_reason="持仓台账缺少有效买入日/买入价/止损价",
                exdiv_adjusted=False,
            ))
            continue

        bars, fmap = loader(sym, cut)
        if bars is None or bars.empty:
            results.append(dict(
                sym=sym, name=name, form=form, sector=sec_code, sector_name=sec_name,
                buy_date=buy_date, shares=shares, holding_days=None,
                entry_price=round(entry_px, 3), stop_price=round(stop_px, 3),
                highest_close=round(rec_hc, 3) if np.isfinite(rec_hc) else None,
                protect_line=None, cur_close=None, cur_low=None, pnl_pct=None,
                exit_action="待核验", exit_reason="未读取到本地K线数据，请检查kdata行情",
                exdiv_adjusted=False,
            ))
            continue

        bdf = bars.copy()
        bdf["date"] = pd.to_datetime(bdf["date"]).dt.normalize()
        sub = bdf[bdf["date"] >= pd.Timestamp(buy_date)].sort_values("date").reset_index(drop=True)
        if sub.empty:
            results.append(dict(
                sym=sym, name=name, form=form, sector=sec_code, sector_name=sec_name,
                buy_date=buy_date, shares=shares, holding_days=0,
                entry_price=round(entry_px, 3), stop_price=round(stop_px, 3),
                highest_close=round(rec_hc, 3) if np.isfinite(rec_hc) else None,
                protect_line=round(stop_px, 3), cur_close=None, cur_low=None, pnl_pct=None,
                exit_action="待核验", exit_reason=f"买入日 {buy_date} 晚于最新行情日 {str(bdf['date'].iloc[-1].date())}",
                exdiv_adjusted=False,
            ))
            continue

        # Detect ex-dividend between buy_date and cut (fmap maps date_str -> qfq/raw ratio anchored to cut=1.0)
        exdiv_adjusted = False
        buy_ratio = fmap.get(buy_date, 1.0)
        if buy_ratio > 0 and not np.isclose(buy_ratio, 1.0, rtol=1e-4):
            entry_adj = entry_px * buy_ratio
            stop_adj = stop_px * buy_ratio
            rec_hc_adj = rec_hc * buy_ratio if np.isfinite(rec_hc) else np.nan
            exdiv_adjusted = True
        else:
            entry_adj, stop_adj, rec_hc_adj = entry_px, stop_px, rec_hc

        holding_days = int((sub["date"] > pd.Timestamp(buy_date)).sum())
        max_close_bar = float(sub["close"].max())
        max_high_bar = float(sub["high"].max())
        highest_close = max(max_close_bar, rec_hc_adj) if np.isfinite(rec_hc_adj) else max_close_bar

        trail_line = 0.85 * highest_close
        protect_line = max(stop_adj, trail_line)

        last = sub.iloc[-1]
        cur_close = float(last["close"])
        cur_low = float(last["low"])
        prev_close = float(last["prev_close"])
        pnl_pct = (cur_close / entry_adj - 1.0) * 100.0

        # Check limit-down lock risk
        lim_ratio = 0.805 if sym[2:].startswith(("300", "301", "688")) else 0.905
        is_limit_down = (prev_close > 0) and (cur_close <= prev_close * lim_ratio) and np.isclose(cur_close, cur_low, rtol=1e-4)

        notes = []
        if exdiv_adjusted:
            notes.append("区间含除权已前复权折算")

        if cur_low <= protect_line + 1e-6 or cur_close <= protect_line + 1e-6:
            exit_action = "明日开盘卖出"
            base_reason = "触及初始止损位" if stop_adj >= trail_line else "触及15%移动保护线"
            if is_limit_down:
                base_reason += "（当日封跌停，明日关注流动性/顺延）"
            notes.insert(0, base_reason)
        elif holding_days >= 60:
            exit_action = "明日开盘卖出"
            notes.insert(0, f"满60交易日到期(已持{holding_days}日)")
        else:
            exit_action = "继续持有"
            dist_pct = (cur_close / protect_line - 1.0) * 100.0
            notes.insert(0, f"距保护线 {dist_pct:+.1f}% (已持{holding_days}/60日)")
            if form.lower() == "trough" and holding_days >= 20 and (max_high_bar / entry_adj - 1.0) < 0.05:
                notes.append("影子提醒: 满20日MFE<5%可关注腾槽")

        results.append(dict(
            sym=sym, name=name, form=form, sector=sec_code, sector_name=sec_name,
            buy_date=buy_date, shares=shares, holding_days=holding_days,
            entry_price=round(entry_adj, 3), stop_price=round(stop_adj, 3),
            highest_close=round(highest_close, 3), protect_line=round(protect_line, 3),
            cur_close=round(cur_close, 3), cur_low=round(cur_low, 3),
            pnl_pct=round(pnl_pct, 2), exit_action=exit_action,
            exit_reason="；".join(notes), exdiv_adjusted=exdiv_adjusted,
        ))
    return results


def extract_stock_candidates_for_cut(scan_res: dict[str, Any], cut: str,
                                     sector_map: dict[str, tuple[str, str]],
                                     open_positions: list[dict[str, Any]],
                                     stock_sleeve_capital: float,
                                     cap: int = 5, max_per_sector: int = 1,
                                     risk_pct: float = 0.01) -> list[dict[str, Any]]:
    """Extract frozen three-pattern signals confirmed ON `cut`, check cap & industry-dedup, and compute lot sizes.

    Uses the EXACT frozen signal definitions from scan_result.json without altering any threshold.
    """
    raw_items = []
    for r in scan_res.get("platform_sig", []):
        if str(r.get("date", ""))[:10] == cut:
            px = float(r.get("close") or r.get("E") or np.nan)
            stop = float(r.get("P") or r.get("pivot") or np.nan)
            raw_items.append(dict(sym=r["sym"], name=r.get("name", ""), form="平台",
                                  ref_price=px, stop_price=stop, stop_note="平台顶pivot"))
    for r in scan_res.get("vcp_sig", []):
        if str(r.get("date", ""))[:10] == cut:
            px = float(r.get("close") or np.nan)
            stop_struct = float(r.get("stop") or np.nan)
            stop_bt = px * 0.925 if np.isfinite(px) else np.nan
            raw_items.append(dict(sym=r["sym"], name=r.get("name", ""), form="VCP",
                                  ref_price=px, stop_price=stop_bt,
                                  stop_note=f"回测固定7.5%(结构低点={stop_struct:.2f})" if np.isfinite(stop_struct) else "回测固定7.5%"))
    for r in scan_res.get("trough_sig", []):
        if str(r.get("date", ""))[:10] == cut:
            px = float(r.get("close") or np.nan)
            stop = float(r.get("stop") or np.nan)
            raw_items.append(dict(sym=r["sym"], name=r.get("name", ""), form="trough",
                                  ref_price=px, stop_price=stop, stop_note="前20日低点"))

    raw_items.sort(key=lambda x: (x["sym"], x["form"]))

    # Always enforce authoritative sector_map on open_positions even if caller passed raw dicts
    validated_pos, _ = validate_and_enrich_positions(open_positions, sector_map)
    open_syms = {p["sym"] for p in validated_pos}
    open_sec_cnt: dict[str, int] = {}
    for p in validated_pos:
        sc = p.get("sector", "UNKNOWN")
        if sc and sc != "UNKNOWN":
            open_sec_cnt[sc] = open_sec_cnt.get(sc, 0) + 1
    slots_left = max(0, cap - len(validated_pos))

    out = []
    planned_sec_cnt = dict(open_sec_cnt)
    planned_new = 0
    for it in raw_items:
        sym = normalize_sym(it["sym"])
        sec_code, sec_name = sector_map.get(sym, ("UNKNOWN", "未知行业"))
        px, st = it["ref_price"], it["stop_price"]
        width = (px - st) / px if (np.isfinite(px) and np.isfinite(st) and px > st > 0) else np.nan

        action = "可开仓"
        reason = ""
        if sym in open_syms:
            action, reason = "跳过", "已持仓同股"
        elif slots_left - planned_new <= 0:
            action, reason = "跳过", f"满仓(cap={cap})"
        elif sec_code != "UNKNOWN" and planned_sec_cnt.get(sec_code, 0) >= max_per_sector:
            action, reason = "跳过", f"行业去重(已有{sec_name}, 限{max_per_sector}只)"
        elif not np.isfinite(width) or width <= 0:
            action, reason = "待核验", "参考价或止损价异常"

        shares = 0
        est_amt = 0.0
        if action == "可开仓":
            risk_amt = stock_sleeve_capital * risk_pct
            raw_sh = risk_amt / (px - st)
            step = 200 if sym[2:].startswith("688") else 100
            shares = int(math.floor(raw_sh / 100.0) * 100)
            if sym[2:].startswith("688") and 0 < shares < 200:
                shares = 0
            max_notional = stock_sleeve_capital * 0.35
            if shares * px > max_notional:
                shares = int(math.floor((max_notional / px) / 100.0) * 100)
                if sym[2:].startswith("688") and shares < 200:
                    shares = 0
            est_amt = shares * px
            if shares < step:
                action, reason = "跳过", "不足最小交易手数"
            else:
                planned_new += 1
                if sec_code != "UNKNOWN":
                    planned_sec_cnt[sec_code] = planned_sec_cnt.get(sec_code, 0) + 1

        out.append(dict(
            sym=sym, name=it["name"], form=it["form"],
            sector=sec_code, sector_name=sec_name,
            ref_close=round(px, 3) if np.isfinite(px) else None,
            stop_price=round(st, 3) if np.isfinite(st) else None,
            width_pct=round(width * 100.0, 2) if np.isfinite(width) else None,
            stop_note=it["stop_note"],
            action=action, reason=reason,
            est_shares=shares, est_amt=round(est_amt, 2),
        ))
    return out


# ---------------------------------------------------------------------------
# Append-Only Auditable Ledgers (Signals + Gap-Aware Forward Paper NAV)
# ---------------------------------------------------------------------------
SIGNAL_LEDGER_COLS = [
    "signal_date", "breadth60", "b_ma5", "b_ma10", "b_ma20", "r20", "env_tier",
    "s5", "s10", "s20", "w_core", "w_core_db", "w_nonc",
    "px_510300", "px_510500", "px_512100",
    "n_stock_new", "n_stock_exec", "stock_syms",
    "engine_version", "engine_hash",
]

PAPER_NAV_COLS = [
    "date", "prev_date",
    "w_core_exec", "w_db_exec", "w_nonc_exec",
    "ret_510500", "ret_512100", "ret_510300",
    "nav_core_etf", "nav_core_db", "nav_nonc_etf",
    "nav_bh_510300", "nav_bh_510500", "nav_bh_512100",
    "turn_core", "turn_db", "turn_nonc",
    "gap_days", "gap_alert", "engine_hash",
]


def load_csv_rows(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        return []
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def ensure_csv_schema(path: Path, target_cols: list[str],
                      row_backfill: Callable[[dict[str, str]], dict[str, Any]] | None = None) -> bool:
    """Losslessly upgrade an existing ledger CSV header when new shadow/audit columns are added."""
    if not path.is_file() or path.stat().st_size == 0:
        return False
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        cur_cols = list(reader.fieldnames or [])
        if cur_cols == target_cols:
            return False
        rows = list(reader)
    upgraded = []
    for r in rows:
        nr = dict(r)
        if row_backfill is not None:
            nr.update(row_backfill(nr))
        upgraded.append({c: nr.get(c, "") for c in target_cols})
    with tempfile.NamedTemporaryFile("w", encoding="utf-8-sig", newline="", dir=path.parent, delete=False) as tmp:
        w = csv.DictWriter(tmp, fieldnames=target_cols)
        w.writeheader()
        w.writerows(upgraded)
        tmp_name = tmp.name
    os.replace(tmp_name, path)
    return True


def append_signal_ledger(ledger_path: Path, row: dict[str, Any]) -> str:
    """Idempotent append-only write keyed by signal_date."""
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    ensure_csv_schema(ledger_path, SIGNAL_LEDGER_COLS, lambda r: {"w_core_db": r.get("w_core_db", "")})
    existing = load_csv_rows(ledger_path)
    if any(r["signal_date"] == str(row["signal_date"]) for r in existing):
        return "exists_skipped"
    if existing and str(row["signal_date"]) < existing[-1]["signal_date"]:
        raise ValueError(f"拒绝倒序写入信号账本: {row['signal_date']} < {existing[-1]['signal_date']}")
    write_header = not ledger_path.is_file() or ledger_path.stat().st_size == 0
    with ledger_path.open("a", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=SIGNAL_LEDGER_COLS)
        if write_header:
            w.writeheader()
        w.writerow({k: row.get(k, "") for k in SIGNAL_LEDGER_COLS})
    return "appended"


def _build_histories_from_single_bars(etf_bars: dict[str, dict[str, Any]]) -> dict[str, pd.DataFrame]:
    out = {}
    for sym in ("sh510500", "sh512100", "sh510300"):
        b = etf_bars.get(sym)
        if b is None:
            return {}
        out[sym] = pd.DataFrame([dict(
            date_str=str(b["date"])[:10],
            open=float(b["open"]),
            close=float(b["close"]),
            prev_close=float(b["prev_close"]),
        )])
    return out


def settle_paper_nav(signal_ledger_path: Path, nav_ledger_path: Path,
                     cut: str, etf_bars: dict[str, dict[str, Any]],
                     eng_hash: str, fee_rt: float = 0.001,
                     etf_histories: dict[str, pd.DataFrame] | None = None) -> str:
    """Settle forward paper-trading NAV up to `cut` with strict gap detection and multi-day catch-up.

    - Tracks 3 parallel tracks:
        1) v1.0 Core-Smooth (nav_core_etf, FROZEN)
        2) Shadow-Deadband |Δw|>=50% (nav_core_db, skips single 1/3 oscillations)
        3) Shadow-NonC (nav_nonc_etf)
      against 3 real ETF Buy&Hold benchmarks (510300 / 510500 / 512100).
    - Gap protection:
        Uses full ETF trading history `etf_histories` to find every trading day strictly in
        (last_nav["date"], cut]. If intermediate trading days were missed (`gap_days > 0`),
        flags `gap_days` & `gap_alert` explicitly and settles EVERY missed day sequentially
        (holding pre-gap weights on days lacking a prior signal) — never silently drops returns!
    """
    nav_ledger_path.parent.mkdir(parents=True, exist_ok=True)
    ensure_csv_schema(
        nav_ledger_path,
        PAPER_NAV_COLS,
        lambda r: {
            "w_db_exec": r.get("w_db_exec", r.get("w_core_exec", "0.0")),
            "nav_core_db": r.get("nav_core_db", r.get("nav_core_etf", "1.0")),
            "turn_db": r.get("turn_db", "0.0"),
            "gap_days": r.get("gap_days", "0"),
            "gap_alert": r.get("gap_alert", ""),
        },
    )
    nav_rows = load_csv_rows(nav_ledger_path)
    if any(r["date"] == cut for r in nav_rows):
        return "exists_skipped"

    hists = etf_histories if etf_histories else _build_histories_from_single_bars(etf_bars)
    if not all(sym in hists and hists[sym] is not None and not hists[sym].empty for sym in ("sh510500", "sh512100", "sh510300")):
        return "missing_etf_bars"

    write_header = not nav_ledger_path.is_file() or nav_ledger_path.stat().st_size == 0
    if not nav_rows:
        init_row = dict(
            date=cut, prev_date="",
            w_core_exec=0.0, w_db_exec=0.0, w_nonc_exec=0.0,
            ret_510500=0.0, ret_512100=0.0, ret_510300=0.0,
            nav_core_etf=1.0, nav_core_db=1.0, nav_nonc_etf=1.0,
            nav_bh_510300=1.0, nav_bh_510500=1.0, nav_bh_512100=1.0,
            turn_core=0.0, turn_db=0.0, turn_nonc=0.0,
            gap_days=0, gap_alert="", engine_hash=eng_hash,
        )
        with nav_ledger_path.open("a", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=PAPER_NAV_COLS)
            if write_header:
                w.writeheader()
            w.writerow(init_row)
        return "initialized_day0"

    last_nav = nav_rows[-1]
    last_date = last_nav["date"]
    if cut <= last_date:
        raise ValueError(f"拒绝倒序结算净值: {cut} <= {last_date}")

    sig_rows = load_csv_rows(signal_ledger_path)
    sig_by_date = {r["signal_date"]: r for r in sig_rows}
    if not any(d < cut for d in sig_by_date):
        return "no_prev_signal"

    # Build indexed bar maps for all 3 ETFs
    bar_maps: dict[str, dict[str, dict[str, float]]] = {}
    for sym in ("sh510500", "sh512100", "sh510300"):
        df = hists[sym]
        bar_maps[sym] = {
            str(r["date_str"])[:10]: dict(
                open=float(r["open"]), close=float(r["close"]), prev_close=float(r["prev_close"])
            )
            for _, r in df.iterrows()
        }

    common_dates = sorted(
        set(bar_maps["sh510500"]) & set(bar_maps["sh512100"]) & set(bar_maps["sh510300"])
    )
    settle_dates = [d for d in common_dates if last_date < d <= cut]
    if not settle_dates:
        return "missing_etf_bars"

    gap_days = max(0, len(settle_dates) - 1)
    missed_dates = settle_dates[:-1]

    cur_date = last_date
    cur_w_core = float(last_nav["w_core_exec"])
    cur_w_db = float(last_nav.get("w_db_exec", cur_w_core))
    cur_w_nonc = float(last_nav["w_nonc_exec"])
    nav_core = float(last_nav["nav_core_etf"])
    nav_db = float(last_nav.get("nav_core_db", nav_core))
    nav_nonc = float(last_nav["nav_nonc_etf"])
    nav_300 = float(last_nav["nav_bh_510300"])
    nav_500 = float(last_nav["nav_bh_510500"])
    nav_1000 = float(last_nav["nav_bh_512100"])

    def _rets(bar: dict[str, float]) -> tuple[float, float, float]:
        pc, o, c = bar["prev_close"], bar["open"], bar["close"]
        return o / pc - 1.0, c / o - 1.0, c / pc - 1.0

    def _step_nav(prev_n: float, cur_w: float, tgt_w: float, on_r: float, id_r: float) -> tuple[float, float]:
        n_open = prev_n * (1.0 + cur_w * on_r)
        dw = abs(tgt_w - cur_w)
        n_rebal = n_open * (1.0 - dw * (fee_rt / 2.0))
        n_close = n_rebal * (1.0 + tgt_w * id_r)
        return n_close, dw

    rows_to_append: list[dict[str, Any]] = []
    for idx_d, d in enumerate(settle_dates):
        prev_sig = sig_by_date.get(cur_date)
        row_alert = ""
        row_gap_days = 0

        if prev_sig is not None:
            w_core_tgt = float(prev_sig["w_core"])
            w_nonc_tgt = float(prev_sig["w_nonc"])
            w_db_tgt = step_deadband_weight(cur_w_db, w_core_tgt, threshold=DEADBAND_THRESHOLD)
            if gap_days > 0 and idx_d == len(settle_dates) - 1:
                row_gap_days = gap_days
                row_alert = f"前序曾漏跑{gap_days}个交易日({missed_dates[0]}~{missed_dates[-1]})已逐日补结"
        else:
            # No signal recorded on `cur_date`: hold prior executed weights unchanged and flag alert!
            w_core_tgt = cur_w_core
            w_db_tgt = cur_w_db
            w_nonc_tgt = cur_w_nonc
            row_gap_days = max(1, gap_days)
            row_alert = f"漏跑缺口补结: 缺少{cur_date}信号, {d}沿用旧权重({cur_w_core*100:.1f}%)"

        on5, id5, cc5 = _rets(bar_maps["sh510500"][d])
        on10, id10, cc10 = _rets(bar_maps["sh512100"][d])
        _, _, cc3 = _rets(bar_maps["sh510300"][d])
        on_blend = 0.5 * on5 + 0.5 * on10
        id_blend = 0.5 * id5 + 0.5 * id10

        nav_core, turn_core = _step_nav(nav_core, cur_w_core, w_core_tgt, on_blend, id_blend)
        nav_db, turn_db = _step_nav(nav_db, cur_w_db, w_db_tgt, on_blend, id_blend)
        nav_nonc, turn_nonc = _step_nav(nav_nonc, cur_w_nonc, w_nonc_tgt, on_blend, id_blend)
        nav_300 *= (1.0 + cc3)
        nav_500 *= (1.0 + cc5)
        nav_1000 *= (1.0 + cc10)

        rows_to_append.append(dict(
            date=d, prev_date=cur_date,
            w_core_exec=round(w_core_tgt, 4),
            w_db_exec=round(w_db_tgt, 4),
            w_nonc_exec=round(w_nonc_tgt, 4),
            ret_510500=round(cc5, 6), ret_512100=round(cc10, 6), ret_510300=round(cc3, 6),
            nav_core_etf=round(nav_core, 6),
            nav_core_db=round(nav_db, 6),
            nav_nonc_etf=round(nav_nonc, 6),
            nav_bh_510300=round(nav_300, 6),
            nav_bh_510500=round(nav_500, 6),
            nav_bh_512100=round(nav_1000, 6),
            turn_core=round(turn_core, 4),
            turn_db=round(turn_db, 4),
            turn_nonc=round(turn_nonc, 4),
            gap_days=row_gap_days,
            gap_alert=row_alert,
            engine_hash=eng_hash,
        ))

        cur_date = d
        cur_w_core = w_core_tgt
        cur_w_db = w_db_tgt
        cur_w_nonc = w_nonc_tgt

    with nav_ledger_path.open("a", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=PAPER_NAV_COLS)
        w.writerows(rows_to_append)

    if gap_days > 0 or any(r["gap_alert"] for r in rows_to_append):
        return f"settled_with_gap({max(gap_days, 1)})"
    return "settled"


def inspect_nav_gaps(nav_rows: list[dict[str, str]]) -> list[dict[str, Any]]:
    """Return any rows in paper_nav ledger that recorded a missed-day gap alert."""
    out = []
    for r in nav_rows:
        try:
            gd = int(float(r.get("gap_days", 0) or 0))
        except (TypeError, ValueError):
            gd = 0
        alert = str(r.get("gap_alert", "")).strip()
        if gd > 0 or alert:
            out.append(dict(date=r.get("date", ""), prev_date=r.get("prev_date", ""), gap_days=gd, gap_alert=alert))
    return out


def load_open_stock_positions(pos_path: Path) -> list[dict[str, Any]]:
    """Load open satellite stock positions (creates template CSV if absent)."""
    pos_path.parent.mkdir(parents=True, exist_ok=True)
    if not pos_path.is_file():
        with pos_path.open("w", encoding="utf-8-sig", newline="") as f:
            w = csv.writer(f)
            w.writerow(["sym", "name", "form", "sector", "sector_name", "buy_date", "entry_price", "stop_price", "shares", "highest_close", "status"])
        return []
    rows = load_csv_rows(pos_path)
    return [r for r in rows if str(r.get("status", "open")).strip().lower() in ("open", "持仓", "")]
