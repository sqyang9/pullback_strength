#!/usr/bin/env python3
"""个股事件风险与 ST/退市风险核查（只读风险标注，不修改任何冻结信号口径）。

四层风险核查（网络异常时自动优雅降级为纯离线核查，绝不阻断每日流水线）：
  1. ST / *ST / 退市整理期风险（名称检测 + 主板近20日疑似5%涨跌幅异常 + 低流动性 amt20<5000万）
  2. A 股财报业绩雷高发日历窗口（1/15-31、4/15-30、7/1-15、8/20-31、10/20-31）
  3. 未来 25 自然日内限售股解禁（东方财富公开接口 RPT_LIFT_STAGE）
  4. 近 15 日重大风险公告标题扫描（东方财富公开公告接口：减持/解禁/业绩预亏/立案处罚/风险提示/退市）
"""
from __future__ import annotations

import json
import urllib.parse
import urllib.request
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
KDATA = REPO.parents[1] / "kdata"

EARNINGS_WINDOWS = [
    ((1, 15), (1, 31), "年报业绩预告高发窗口"),
    ((4, 15), (4, 30), "年报/一季报压哨披露雷区"),
    ((7, 1), (7, 15), "中报业绩预告窗口"),
    ((8, 20), (8, 31), "中报压哨披露雷区"),
    ((10, 20), (10, 31), "三季报压哨披露雷区"),
]

RISK_KEYWORDS = [
    ("减持", "减持公告"),
    ("解禁", "解禁公告"),
    ("预亏", "业绩预亏"),
    ("预减", "业绩预减"),
    ("业绩预告", "业绩预告"),
    ("业绩快报", "业绩快报"),
    ("立案", "立案调查"),
    ("行政处罚", "行政处罚"),
    ("警示函", "监管警示函"),
    ("问询函", "交易所问询"),
    ("退市", "退市风险"),
    ("*ST", "*ST风险"),
    ("风险警示", "风险警示"),
    ("风险提示", "异常/风险提示"),
]


def check_earnings_window(cut: str) -> str | None:
    dt = datetime.strptime(cut[:10], "%Y-%m-%d")
    md = (dt.month, dt.day)
    for start_md, end_md, label in EARNINGS_WINDOWS:
        if start_md <= md <= end_md:
            return label
    return None


def check_st_name(name: str) -> list[str]:
    flags = []
    up = str(name or "").upper()
    if "ST" in up:
        flags.append("ST/*ST风险股")
    if "退" in up:
        flags.append("退市整理风险")
    return flags


def check_local_bar_risks(sym: str, cut: str, kdata_dir: Path = KDATA) -> list[str]:
    flags = []
    p = kdata_dir / "parquet" / "day" / "none" / sym[:2].upper() / f"{sym[2:]}.parquet"
    if not p.is_file():
        return flags
    try:
        df = pd.read_parquet(p, columns=["datetime", "close", "volume"]).rename(columns={"datetime": "date"})
        df["date"] = pd.to_datetime(df["date"]).dt.normalize()
        df = df[df["date"] <= pd.Timestamp(cut)].sort_values("date").tail(21)
        if len(df) >= 5:
            amt20 = float((df["close"] * df["volume"]).tail(20).mean())
            if amt20 < 50e6:
                flags.append(f"低流动性(20日均额{amt20/1e8:.2f}亿<0.5亿)")
            # Check suspected ST 5% cap on main board (3+ bars clustering at ~5% without exceeding 5.3%)
            code = sym[2:]
            if not code.startswith(("688", "689", "300", "301", "8", "4", "920")):
                rets = df["close"].pct_change().dropna().abs().values
                if len(rets) >= 10 and rets.max() <= 0.053 and (rets >= 0.047).sum() >= 3:
                    flags.append("疑似5%涨跌幅(ST波动特征)")
    except Exception:
        pass
    return flags


def _http_json(url: str, timeout: float = 5.0) -> dict[str, Any]:
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8", errors="ignore"))


def fetch_upcoming_unlocks(code6: str, cut: str, horizon_days: int = 25, timeout: float = 5.0) -> tuple[list[str], bool]:
    """Query EastMoney RPT_LIFT_STAGE for restricted share unlocks within [cut, cut+horizon_days]."""
    flt = urllib.parse.quote(f'(SECURITY_CODE="{code6}")')
    url = (
        "https://datacenter-web.eastmoney.com/api/data/v1/get"
        f"?reportName=RPT_LIFT_STAGE&columns=SECURITY_CODE,FREE_DATE,FREE_SHARES,FREE_RATIO"
        f"&filter={flt}&pageSize=5&sortColumns=FREE_DATE&sortTypes=-1"
    )
    try:
        data = _http_json(url, timeout=timeout)
        rows = (data.get("result") or {}).get("data") or []
    except Exception:
        return [], False
    d0 = datetime.strptime(cut[:10], "%Y-%m-%d").date()
    d1 = d0 + timedelta(days=horizon_days)
    flags = []
    for r in rows:
        fd = str(r.get("FREE_DATE") or "")[:10]
        if len(fd) != 10:
            continue
        try:
            fdt = datetime.strptime(fd, "%Y-%m-%d").date()
        except ValueError:
            continue
        if d0 <= fdt <= d1:
            ratio = r.get("FREE_RATIO")
            rtxt = f"占比{float(ratio)*100:.1f}%" if ratio is not None else ""
            flags.append(f"限售解禁({fd}{' ' + rtxt if rtxt else ''})")
    return flags, True


def fetch_recent_risk_notices(code6: str, cut: str, lookback_days: int = 15, timeout: float = 5.0) -> tuple[list[str], bool]:
    """Scan recent stock announcements from EastMoney for reduction/earnings/regulatory risks."""
    url = f"https://np-anotice-stock.eastmoney.com/api/security/ann?page_size=15&page_index=1&ann_type=A&stock_list={code6}"
    try:
        data = _http_json(url, timeout=timeout)
        rows = (data.get("data") or {}).get("list") or []
    except Exception:
        return [], False
    d1 = datetime.strptime(cut[:10], "%Y-%m-%d").date()
    d0 = d1 - timedelta(days=lookback_days)
    seen_tags = set()
    flags = []
    for r in rows:
        nd = str(r.get("notice_date") or "")[:10]
        title = str(r.get("title") or "")
        if len(nd) == 10:
            try:
                ndt = datetime.strptime(nd, "%Y-%m-%d").date()
                if ndt < d0 or ndt > d1 + timedelta(days=2):
                    continue
            except ValueError:
                pass
        for kw, tag in RISK_KEYWORDS:
            if kw in title and tag not in seen_tags:
                seen_tags.add(tag)
                flags.append(f"{tag}({nd})")
    return flags, True


def check_stock_events(sym: str, name: str, cut: str, online: bool = True,
                       kdata_dir: Path = KDATA, timeout: float = 5.0) -> dict[str, Any]:
    code6 = sym[2:] if sym[:2].lower() in ("sh", "sz", "bj") else sym
    code6 = code6.zfill(6)
    flags: list[str] = []
    flags.extend(check_st_name(name))
    flags.extend(check_local_bar_risks(sym, cut, kdata_dir=kdata_dir))
    ew = check_earnings_window(cut)
    if ew:
        flags.append(ew)

    online_ok = False
    if online:
        u_flags, u_ok = fetch_upcoming_unlocks(code6, cut, timeout=timeout)
        n_flags, n_ok = fetch_recent_risk_notices(code6, cut, timeout=timeout)
        flags.extend(u_flags)
        flags.extend(n_flags)
        online_ok = u_ok or n_ok

    level = "高风险" if any(k in "".join(flags) for k in ("ST", "退市", "立案", "处罚", "预亏", "解禁", "减持")) else ("注意" if flags else "干净")
    return dict(
        sym=sym, code=code6, name=name, cut=cut,
        risk_level=level,
        flags=flags,
        online_checked=online_ok,
    )


def batch_check_candidates(candidates: list[dict[str, Any]], cut: str, online: bool = True,
                           max_online: int = 25) -> list[dict[str, Any]]:
    """Run read-only event/ST check on candidate dicts containing {sym, name}."""
    seen = set()
    out = []
    online_cnt = 0
    for c in candidates:
        sym = str(c.get("sym") or "")
        if not sym or sym in seen:
            continue
        seen.add(sym)
        do_online = online and (online_cnt < max_online)
        if do_online:
            online_cnt += 1
        res = check_stock_events(sym, str(c.get("name") or ""), cut, online=do_online)
        res["form"] = c.get("form", "")
        out.append(res)
    return out
