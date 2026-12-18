"""板块强弱时间序列：均线条件 + 横截面相对排名。

产出 02_build/sector_strength.parquet
  date, sector, sector_name, close, ma20, ma60, ret20, rank_pct, is_strong
"""
import os
import sys

import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
ROOT = r"E:\00_programing\A股数据\research\pullback_strength"
IDX = os.path.join(ROOT, "01_data", "sector_index.parquet")
LIST = os.path.join(ROOT, "01_data", "sector_list.csv")
OUT = os.path.join(ROOT, "02_build")
os.makedirs(OUT, exist_ok=True)

TOPQ = 0.20          # 前 20% 视为强
START = "2010-01-01"


def main():
    s = pd.read_csv(os.path.join(ROOT, "01_data", "sector_dedup.csv"))
    keep = set(s.sector)
    print(f"纳入板块 {len(keep)} 个（成分>=20 且已去重）")

    df = pd.read_parquet(IDX)
    df = df[df.sector.isin(keep)].copy()
    df = df.sort_values(["sector", "date"])

    g = df.groupby("sector", group_keys=False)
    df["ma20"] = g["close"].transform(lambda x: x.rolling(20, min_periods=20).mean())
    df["ma60"] = g["close"].transform(lambda x: x.rolling(60, min_periods=60).mean())
    df["ret20"] = g["close"].transform(lambda x: x.pct_change(20))
    df["ret60"] = g["close"].transform(lambda x: x.pct_change(60))

    df = df[df.date >= START]
    df = df.dropna(subset=["ma60", "ret20"])

    # 每日横截面排名（只在当日有数据的板块中排名）
    df["rank_pct"] = df.groupby("date")["ret20"].rank(pct=True, ascending=True)
    df["is_strong"] = ((df["close"] > df["ma20"]) &
                       (df["close"] > df["ma60"]) &
                       (df["rank_pct"] > 1 - TOPQ))

    out = df[["date", "sector", "sector_name", "close", "ma20", "ma60",
              "ret20", "ret60", "rank_pct", "is_strong"]].copy()
    out.to_parquet(os.path.join(OUT, "sector_strength.parquet"), index=False)

    print(f"输出 {len(out):,} 行 | {out.date.min().date()} ~ {out.date.max().date()}")
    print(f"板块-日 记录数 {out.groupby('date').size().median():.0f} 个/日")
    daily = out.groupby("date")["is_strong"].sum()
    print(f"每日强势板块数: 均值 {daily.mean():.1f} 中位 {daily.median():.0f} "
          f"最少 {daily.min()} 最多 {daily.max()}")

    last = out[out.date == out.date.max()].sort_values("rank_pct", ascending=False)
    print(f"\n最新交易日 {out.date.max().date()} 强势板块 TOP15:")
    for _, r in last[last.is_strong].head(15).iterrows():
        print(f"  {r.sector_name:<12} 20日涨幅 {r.ret20*100:6.2f}%  "
              f"排名 {r.rank_pct*100:.1f}%")


if __name__ == "__main__":
    main()
