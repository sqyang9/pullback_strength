"""面板加载：把 5000+ 只个股 parquet 拼成 日期 × 代码 的宽表矩阵。"""
import glob
import os

import numpy as np
import pandas as pd

ROOT = r"E:\00_programing\A股数据\research\pullback_strength"
HFQ = os.path.join(ROOT, "01_data", "stock_hfq")
COLS = ["open", "high", "low", "close", "volume"]


def _files():
    return sorted(glob.glob(os.path.join(HFQ, "*", "*.parquet")))


def load(codes=None, start="2009-06-01"):
    """返回 dict[str, DataFrame]，索引为交易日，列为股票代码。"""
    files = _files()
    if codes is not None:
        cs = set(codes)
        files = [f for f in files if os.path.basename(f)[:-8] in cs]
    buckets = {k: {} for k in COLS}
    for f in files:
        code = os.path.basename(f)[:-8]
        try:
            df = pd.read_parquet(f)
        except Exception:  # noqa: BLE001
            continue
        if not len(df):
            continue
        df = df[df.date >= start]
        if not len(df):
            continue
        df = df.set_index("date")
        for k in COLS:
            buckets[k][code] = df[k].astype("float32")
    out = {}
    for k in COLS:
        m = pd.DataFrame(buckets[k])
        m = m.sort_index()
        out[k] = m
    return out


def sector_maps(dates, codes):
    """返回 (sec_strong, sec_ret20) 两个 与 codes 对齐的 DataFrame。"""
    own = pd.read_parquet(os.path.join(ROOT, "01_data", "stock_sector.parquet"))
    ss = pd.read_parquet(os.path.join(ROOT, "02_build", "sector_strength.parquet"))
    piv_strong = ss.pivot(index="date", columns="sector", values="is_strong")
    piv_ret = ss.pivot(index="date", columns="sector", values="ret20")

    n, m = len(dates), len(codes)
    strong = np.zeros((n, m), dtype=bool)
    sret = np.full((n, m), np.nan, dtype="float32")
    colpos = {c: i for i, c in enumerate(codes)}
    ok = 0
    for sec, grp in own.groupby("sector"):
        if sec not in piv_strong.columns:
            continue
        pos = [colpos[c] for c in grp.code if c in colpos]
        if not pos:
            continue
        s = piv_strong[sec].reindex(dates).fillna(False).to_numpy(dtype=bool)
        r = piv_ret[sec].reindex(dates).to_numpy(dtype="float32")
        strong[:, pos] = s[:, None]
        sret[:, pos] = r[:, None]
        ok += len(pos)
    return strong, sret, ok


def days_since_high(close, window=20):
    """距最近一次创 window 日新高的天数，向量化。"""
    hh = close.rolling(window, min_periods=window).max()
    is_high = (close >= hh).to_numpy()
    idx = np.arange(len(close))[:, None]
    last = np.where(is_high, idx, -1)
    last = np.maximum.accumulate(last, axis=0)
    return idx - last


def sector_rank(ret20, codes, own):
    """个股在其主板块内的 20 日涨幅百分位排名（每日横截面）。"""
    out = np.full(ret20.shape, np.nan, dtype="float32")
    colpos = {c: i for i, c in enumerate(codes)}
    arr = ret20.to_numpy(dtype="float32")
    for sec, grp in own.groupby("sector"):
        pos = [colpos[c] for c in grp.code if c in colpos]
        if len(pos) < 5:
            continue
        sub = arr[:, pos]
        mask = np.isfinite(sub)
        filled = np.where(mask, sub, np.inf)
        order = np.argsort(np.argsort(filled, axis=1), axis=1).astype("float32")
        order = np.where(mask, order, np.nan)
        cnt = mask.sum(axis=1, keepdims=True)
        rank = order / np.maximum(cnt - 1, 1)
        out[:, pos] = rank.astype("float32")
    return out
