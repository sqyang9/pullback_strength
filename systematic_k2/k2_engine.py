#!/usr/bin/env python3
"""口径二（全定量双引擎）核心模块 — 冻结规则、零未来函数、可审计账本。

设计原则（不改任何口径一冻结信号定义 signals.py）：
  Engine 1 · ETF 核心仓（默认 50% 资金，可选 100% 纯 ETF 模式）：
    - 标的：510500（中证500ETF，50%）+ 512100（中证1000ETF，50%）；闲置现金配 511880 货币ETF/逆回购。
    - 主信号（Core-Smooth，零空洞多周期宽度扩张）：
        在全市场站上 MA60 占比 breadth60 上，分别对 MA5 / MA10 / MA20 计算迟滞扩张状态：
        * 若 breadth60 > 0.80 -> 状态=1（强尾风）
        * 若当前状态=0 且 breadth60 > MA_k + 0.01 -> 切换为 1
        * 若当前状态=1 且 已持有>=2日 且 breadth60 < MA_k - 0.01 -> 切换为 0
        取三周期等权均值 W_core ∈ {0%, 33.3%, 66.7%, 100%}。
    - 影子对照（Core-NonC，低仓狙击版）：
        breadth60 > 0.80 OR (breadth60 <= 0.60 且 全A等权20日涨幅 > 5%) -> 100%，否则 0%。
    - 执行：T 日收盘计算信号 -> T+1 开盘按 100 股整手调仓（单日变动 <5% 可选忽略以防琐碎磨损）。

  Engine 2 · 三形态个股卫星仓（默认 50% 资金，复用冻结 scan_result.json）：
    - 信号源：直接读取当日 research-v2/local_runs/<cut>_*/scan_result.json 的冻结三形态新确认信号。
    - 唯一实证有效的风控层：同时持仓上限 cap=5，且 **持仓同行业限 1 只**（基于 01_data/stock_sector.parquet）。
    - 定仓：单笔计划风险 = 卫星仓净值 × 1%，股数 = floor(计划风险 / (参考入场价 - 止损价) / 100) × 100。
    - 退出：沿用冻结规则（T+1，protect = max(止损, 0.85×持仓最高收盘)，60 日到期，一字跌停顺延）。

本模块为纯函数 + 显式路径 I/O，不触碰任何口径一文件。
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import re
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ENGINE_VERSION = "k2_v1.0_frozen_20261226"

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
RUNS_DIR = REPO / "research-v2" / "local_runs"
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


def compute_macro_signals(mkt_df: pd.DataFrame) -> pd.DataFrame:
    """Compute strictly causal daily macro ETF signals on market.csv DataFrame.

    Required columns: date, breadth60, idx.
    Returns DataFrame with:
      b_ma5, b_ma10, b_ma20, r20, s5, s10, s20, w_core, w_nonc, env_tier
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


def load_etf_bar_on_or_before(mkt_code: str, code: str, cut: str, kdata_day: Path = KDATA_DAY) -> dict[str, Any] | None:
    """Read ETF OHLC on or before cut date (with previous trading day close for split/return checks)."""
    fp = kdata_day / mkt_code / f"{code}.parquet"
    if not fp.is_file():
        return None
    df = pd.read_parquet(fp, columns=["datetime", "open", "high", "low", "close"])
    df = df.rename(columns={"datetime": "date"})
    df["date"] = pd.to_datetime(df["date"]).dt.normalize()
    df = df[df["date"] <= pd.Timestamp(cut)].sort_values("date").drop_duplicates("date").reset_index(drop=True)
    if df.empty:
        return None
    last = df.iloc[-1]
    prev_close = float(df["close"].iloc[-2]) if len(df) >= 2 else float(last["open"])
    return dict(
        symbol=f"{mkt_code.lower()}{code}",
        date=str(last["date"].date()),
        open=float(last["open"]),
        close=float(last["close"]),
        prev_close=prev_close,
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
                       etf_prices: dict[str, float]) -> list[dict[str, Any]]:
    """Compute exact 100-share lot targets for ETF Core sleeve."""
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
        orders.append(dict(
            sym=sym, code=code, name=name,
            sleeve_weight_pct=round(alloc_w * 100.0, 2),
            ref_close=round(px, 4) if np.isfinite(px) else None,
            target_amt=round(target_amt, 2),
            target_shares=lots,
            est_amt=round(actual_amt, 2),
        ))
    return orders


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
            # 口径二 backtest uses fixed 7.5% stop for VCP sizing (while displaying structural stop separately)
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

    # Deterministic neutral tie-break matching systematic.py: sym asc, form asc
    raw_items.sort(key=lambda x: (x["sym"], x["form"]))

    open_syms = {p["sym"] for p in open_positions}
    open_sec_cnt: dict[str, int] = {}
    for p in open_positions:
        sc = p.get("sector", "UNKNOWN")
        if sc and sc != "UNKNOWN":
            open_sec_cnt[sc] = open_sec_cnt.get(sc, 0) + 1
    slots_left = max(0, cap - len(open_positions))

    out = []
    planned_sec_cnt = dict(open_sec_cnt)
    planned_new = 0
    for it in raw_items:
        sym = it["sym"]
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
            # Cap single stock notional to remaining stock sleeve cash / 35% sleeve cap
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
# Append-Only Auditable Ledgers (Signals + Forward Paper NAV)
# ---------------------------------------------------------------------------
SIGNAL_LEDGER_COLS = [
    "signal_date", "breadth60", "b_ma5", "b_ma10", "b_ma20", "r20", "env_tier",
    "s5", "s10", "s20", "w_core", "w_nonc",
    "px_510300", "px_510500", "px_512100",
    "n_stock_new", "n_stock_exec", "stock_syms",
    "engine_version", "engine_hash",
]

PAPER_NAV_COLS = [
    "date", "prev_date",
    "w_core_exec", "w_nonc_exec",
    "ret_510500", "ret_512100", "ret_510300",
    "nav_core_etf", "nav_nonc_etf",
    "nav_bh_510300", "nav_bh_510500", "nav_bh_512100",
    "turn_core", "turn_nonc", "engine_hash",
]


def load_csv_rows(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        return []
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def append_signal_ledger(ledger_path: Path, row: dict[str, Any]) -> str:
    """Idempotent append-only write keyed by signal_date."""
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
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


def settle_paper_nav(signal_ledger_path: Path, nav_ledger_path: Path,
                     cut: str, etf_bars: dict[str, dict[str, Any]],
                     eng_hash: str, fee_rt: float = 0.001) -> str:
    """Settle forward paper-trading NAV for `cut` using YESTERDAY's recorded signal weights
    and TODAY's actual ETF open/close prices (strictly zero lookahead!).
    """
    nav_ledger_path.parent.mkdir(parents=True, exist_ok=True)
    nav_rows = load_csv_rows(nav_ledger_path)
    if any(r["date"] == cut for r in nav_rows):
        return "exists_skipped"

    sig_rows = load_csv_rows(signal_ledger_path)
    # Find the most recent signal row strictly BEFORE `cut`
    prev_sigs = [r for r in sig_rows if r["signal_date"] < cut]
    b500 = etf_bars.get("sh510500")
    b1000 = etf_bars.get("sh512100")
    b300 = etf_bars.get("sh510300")
    if not (b500 and b1000 and b300):
        return "missing_etf_bars"

    write_header = not nav_ledger_path.is_file() or nav_ledger_path.stat().st_size == 0
    if not nav_rows:
        # Anchor Day 0 at NAV = 1.0000
        init_row = dict(
            date=cut, prev_date="", w_core_exec=0.0, w_nonc_exec=0.0,
            ret_510500=0.0, ret_512100=0.0, ret_510300=0.0,
            nav_core_etf=1.0, nav_nonc_etf=1.0,
            nav_bh_510300=1.0, nav_bh_510500=1.0, nav_bh_512100=1.0,
            turn_core=0.0, turn_nonc=0.0, engine_hash=eng_hash,
        )
        with nav_ledger_path.open("a", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=PAPER_NAV_COLS)
            if write_header:
                w.writeheader()
            w.writerow(init_row)
        return "initialized_day0"

    if not prev_sigs:
        return "no_prev_signal"

    last_nav = nav_rows[-1]
    prev_sig = prev_sigs[-1]
    if cut <= last_nav["date"]:
        raise ValueError(f"拒绝倒序结算净值: {cut} <= {last_nav['date']}")

    w_core_prev = float(last_nav["w_core_exec"])
    w_nonc_prev = float(last_nav["w_nonc_exec"])
    w_core_tgt = float(prev_sig["w_core"])
    w_nonc_tgt = float(prev_sig["w_nonc"])

    # Compute exact overnight (prev_close -> today_open) and intraday (today_open -> today_close) returns
    def _rets(bar: dict[str, Any]) -> tuple[float, float, float]:
        pc, o, c = bar["prev_close"], bar["open"], bar["close"]
        r_on = o / pc - 1.0
        r_id = c / o - 1.0
        r_cc = c / pc - 1.0
        return r_on, r_id, r_cc

    on5, id5, cc5 = _rets(b500)
    on10, id10, cc10 = _rets(b1000)
    _, _, cc3 = _rets(b300)

    on_blend = 0.5 * on5 + 0.5 * on10
    id_blend = 0.5 * id5 + 0.5 * id10

    def _step_nav(prev_n: float, cur_w: float, tgt_w: float) -> tuple[float, float]:
        n_open = prev_n * (1.0 + cur_w * on_blend)
        dw = abs(tgt_w - cur_w)
        n_rebal = n_open * (1.0 - dw * (fee_rt / 2.0))
        n_close = n_rebal * (1.0 + tgt_w * id_blend)
        return n_close, dw

    nav_core, turn_core = _step_nav(float(last_nav["nav_core_etf"]), w_core_prev, w_core_tgt)
    nav_nonc, turn_nonc = _step_nav(float(last_nav["nav_nonc_etf"]), w_nonc_prev, w_nonc_tgt)

    new_row = dict(
        date=cut, prev_date=last_nav["date"],
        w_core_exec=round(w_core_tgt, 4), w_nonc_exec=round(w_nonc_tgt, 4),
        ret_510500=round(cc5, 6), ret_512100=round(cc10, 6), ret_510300=round(cc3, 6),
        nav_core_etf=round(nav_core, 6), nav_nonc_etf=round(nav_nonc, 6),
        nav_bh_510300=round(float(last_nav["nav_bh_510300"]) * (1.0 + cc3), 6),
        nav_bh_510500=round(float(last_nav["nav_bh_510500"]) * (1.0 + cc5), 6),
        nav_bh_512100=round(float(last_nav["nav_bh_512100"]) * (1.0 + cc10), 6),
        turn_core=round(turn_core, 4), turn_nonc=round(turn_nonc, 4),
        engine_hash=eng_hash,
    )
    with nav_ledger_path.open("a", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=PAPER_NAV_COLS)
        w.writerow(new_row)
    return "settled"


def load_open_stock_positions(pos_path: Path) -> list[dict[str, Any]]:
    """Load manually/mechanically tracked open satellite stock positions (creates template if absent)."""
    pos_path.parent.mkdir(parents=True, exist_ok=True)
    if not pos_path.is_file():
        with pos_path.open("w", encoding="utf-8-sig", newline="") as f:
            w = csv.writer(f)
            w.writerow(["sym", "name", "form", "sector", "sector_name", "buy_date", "entry_price", "stop_price", "shares", "highest_close", "status"])
        return []
    rows = load_csv_rows(pos_path)
    return [r for r in rows if str(r.get("status", "open")).strip().lower() in ("open", "持仓", "")]
