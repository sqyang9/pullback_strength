"""Local kdata + cached Sina qfq adapter for platform_stand_follow_20261225.

Keeps all strategy/statistical logic intact while reading local parquet bars
(kdata/parquet/{day,hour}/none) and cached qfq factors (research-v2/local_runs/qfq),
and choosing Windows/Linux CJK matplotlib fonts automatically.
"""
from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
KDATA = REPO.parents[1] / "kdata"
RUNS = REPO / "research-v2" / "local_runs"
QFQ_CACHE = RUNS / "qfq"
DAILY_DIR = REPO / "research-v2" / "daily"

if str(DAILY_DIR) not in sys.path:
    sys.path.insert(0, str(DAILY_DIR))
import signals as S  # noqa: E402


def setup_cjk_font() -> None:
    import matplotlib.pyplot as plt
    from matplotlib import font_manager

    for fp in (
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
        "/usr/share/fonts/opentype/noto/NotoSerifCJK-Regular.ttc",
    ):
        if os.path.exists(fp):
            font_manager.fontManager.addfont(fp)
    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["font.sans-serif"] = [
        "Microsoft YaHei",
        "SimHei",
        "Noto Sans CJK JP",
        "WenQuanYi Micro Hei",
        "DejaVu Sans",
    ]
    plt.rcParams["axes.unicode_minus"] = False


def latest_run_dir() -> Path:
    candidates = []
    if RUNS.exists():
        for p in RUNS.iterdir():
            if not p.is_dir():
                continue
            if not re.match(r"^\d{4}-\d{2}-\d{2}_", p.name):
                continue
            if (p / "market.csv").is_file() and (p / "input.json").is_file():
                candidates.append(p)
    if not candidates:
        raise FileNotFoundError(f"No valid local_runs/*/market.csv found under {RUNS}")
    return sorted(candidates, key=lambda p: p.name)[-1]


def latest_market_csv() -> str:
    return str(latest_run_dir() / "market.csv")


def latest_cut_date() -> str:
    return latest_run_dir().name[:10]


def load_names() -> dict[str, str]:
    try:
        meta = json.loads((latest_run_dir() / "input.json").read_text(encoding="utf8"))
        return dict(meta["names"])
    except Exception:
        return {}


def list_symbols() -> list[str]:
    names = load_names()
    if names:
        return sorted(names)
    syms = []
    for market in ("SH", "SZ", "BJ"):
        d = KDATA / "parquet" / "day" / "none" / market
        if not d.exists():
            continue
        for fp in d.glob("*.parquet"):
            sym = market.lower() + fp.stem
            if (QFQ_CACHE / f"{sym}.json").is_file():
                syms.append(sym)
    return sorted(syms)


def _parquet_path(kind: str, sym: str) -> Path:
    return KDATA / "parquet" / kind / "none" / sym[:2].upper() / f"{sym[2:]}.parquet"


def load_raw_df(sym: str, cut: str | None = None, min_bars: int = 1) -> pd.DataFrame | None:
    path = _parquet_path("day", sym)
    if not path.is_file():
        return None
    cols = ["datetime", "open", "high", "low", "close", "volume"]
    raw = pd.read_parquet(path, columns=cols).rename(columns={"datetime": "date"})
    raw["date"] = pd.to_datetime(raw["date"]).dt.normalize()
    if cut is not None:
        raw = raw.loc[raw["date"] <= pd.Timestamp(cut)]
    raw = raw.sort_values("date").drop_duplicates("date").reset_index(drop=True)
    for c in cols[1:]:
        raw[c] = raw[c].astype(float)
    raw = raw.loc[(raw["close"] > 0) & (raw["volume"] > 0)].reset_index(drop=True)
    if len(raw) < min_bars:
        return None
    return raw


def load_qfq_df(sym: str, cut: str | None = None, min_bars: int = 200) -> pd.DataFrame | None:
    path = _parquet_path("day", sym)
    fac_path = QFQ_CACHE / f"{sym}.json"
    if not path.is_file() or not fac_path.is_file():
        return None
    cols = ["datetime", "open", "high", "low", "close", "volume"]
    raw = pd.read_parquet(path, columns=cols).rename(columns={"datetime": "day"})
    raw["day"] = pd.to_datetime(raw["day"]).dt.normalize()
    if cut is not None:
        raw = raw.loc[raw["day"] <= pd.Timestamp(cut)]
    raw = raw.sort_values("day")
    if raw["day"].duplicated().any():
        raw = raw.drop_duplicates("day", keep="last")
    raw = raw.loc[raw["volume"] > 0].reset_index(drop=True)
    if len(raw) < min_bars:
        return None
    prices = raw[cols[1:]].to_numpy(dtype=float)
    if not np.isfinite(prices).all() or prices.min() <= 0:
        return None
    fac = json.loads(fac_path.read_text(encoding="utf8"))["rows"]
    df = S.qfq_df(raw, fac, min_bars=min_bars)
    if df is None or not len(df):
        return None
    scale = float(raw["close"].iloc[-1]) / float(df["close"].iloc[-1])
    if not np.isclose(scale, 1.0, rtol=1e-12):
        df[["open", "high", "low", "close"]] = df[["open", "high", "low", "close"]] * scale
    return df.reset_index(drop=True)


def load_1h_df(sym: str) -> pd.DataFrame:
    path = _parquet_path("hour", sym)
    if not path.is_file():
        raise FileNotFoundError(f"1h parquet not found: {path}")
    cols = ["datetime", "open", "high", "low", "close", "volume"]
    df = pd.read_parquet(path, columns=cols).rename(columns={"datetime": "day"})
    df["day"] = pd.to_datetime(df["day"])
    for c in cols[1:]:
        df[c] = df[c].astype(float)
    df = df.sort_values("day").drop_duplicates("day", keep="last").reset_index(drop=True)
    return df
