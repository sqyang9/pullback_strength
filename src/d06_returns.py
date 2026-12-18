"""事件后收益：T+1 开盘买入，持有 5/10/20/40 日，算绝对收益与双基准超额。

产出 02_build/event_returns.parquet
"""
import json
import os
import sys
import urllib.request

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lib_panel as LP  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
ROOT = LP.ROOT
OUT = os.path.join(ROOT, "02_build")
DATA = os.path.join(ROOT, "01_data")
HORIZONS = [5, 10, 20, 40]
COST = 0.002          # 双边成本（佣金+印花税+滑点）
BENCH = {"mkt": "1.000985", "hs300": "1.000300", "cyb": "0.399006"}
UA = {"User-Agent": "Mozilla/5.0"}


def fetch_bench():
    path = os.path.join(DATA, "benchmark.parquet")
    if os.path.exists(path):
        return pd.read_parquet(path)
    frames = []
    for k, secid in BENCH.items():
        url = ("https://push2his.eastmoney.com/api/qt/stock/kline/get?"
               f"secid={secid}&fields1=f1,f2,f3,f4,f5,f6"
               "&fields2=f51,f52,f53&klt=101&fqt=1&beg=20090101&end=20500101&lmt=100000")
        d = json.loads(urllib.request.urlopen(
            urllib.request.Request(url, headers=UA), timeout=25).read().decode())
        rows = [(x.split(",")[0], float(x.split(",")[2])) for x in d["data"]["klines"]]
        f = pd.DataFrame(rows, columns=["date", "close"])
        f["date"] = pd.to_datetime(f["date"])
        f["bench"] = k
        frames.append(f)
    out = pd.concat(frames)
    out.to_parquet(path, index=False)
    return out


def main():
    ev = pd.read_parquet(os.path.join(OUT, "pullback_events.parquet"))
    panels = LP.load()
    close = panels["close"]
    open_ = panels["open"]
    vol = panels["volume"]
    dates = close.index
    codes = list(close.columns)
    pos_date = {d: i for i, d in enumerate(dates)}
    pos_code = {c: j for j, c in enumerate(codes)}
    C = close.to_numpy(dtype="float32")
    O = open_.to_numpy(dtype="float32")
    V = vol.to_numpy(dtype="float32")
    T = len(dates)

    # 基准
    bm = fetch_bench()
    bm_piv = bm.pivot(index="date", columns="bench", values="close").reindex(dates).ffill()
    # 板块指数
    si = pd.read_parquet(os.path.join(DATA, "sector_index.parquet"))
    si_piv = si.pivot(index="date", columns="sector", values="close").reindex(dates).ffill()

    rows = []
    for r in ev.itertuples(index=False):
        i = pos_date.get(r.date)
        j = pos_code.get(r.code)
        if i is None or j is None or i + 1 >= T or i + 40 >= T:
            continue
        buy = O[i + 1, j]
        if not np.isfinite(buy) or buy <= 0:
            continue
        if V[i + 1, j] <= 0 or V[i, j] <= 0:
            continue
        gap = buy / C[i, j] - 1
        if gap >= 0.098:                       # T+1 开盘接近涨停，买不进
            continue
        d = {"date": r.date, "code": r.code, "sector": r.sector,
             "label": r.label, "gap": gap}
        for h in HORIZONS:
            if i + h >= T:
                d[f"ret{h}"] = np.nan
                continue
            sell = C[i + h, j]
            ret = sell / buy - 1 if sell > 0 else np.nan
            d[f"ret{h}"] = ret
            d[f"sec{h}"] = (si_piv[r.sector].iloc[i + h] /
                            si_piv[r.sector].iloc[i + 1] - 1
                            if r.sector in si_piv.columns else np.nan)
            for b in BENCH:
                d[f"{b}{h}"] = (bm_piv[b].iloc[i + h] / bm_piv[b].iloc[i + 1] - 1)
        rows.append(d)

    out = pd.DataFrame(rows)
    # 超额收益
    for h in HORIZONS:
        out[f"ex_sec{h}"] = out[f"ret{h}"] - out[f"sec{h}"]
        out[f"ex_mkt{h}"] = out[f"ret{h}"] - out[f"mkt{h}"]
        out[f"net{h}"] = out[f"ret{h}"] - COST
        out[f"ex_sec_net{h}"] = out[f"ex_sec{h}"] - COST
    out.to_parquet(os.path.join(OUT, "event_returns.parquet"), index=False)

    print(f"有效样本 {len(out):,} / 原事件 {len(ev):,} "
          f"(剔除 {len(ev)-len(out):,}：涨停买不进/停牌/数据不足)")
    print(f"时间范围 {out.date.min().date()} ~ {out.date.max().date()}")
    print("\n=== 各形态 20 日超额（相对板块，扣 0.2% 成本）===")
    g = out.groupby("label").agg(
        n=("ex_sec_net20", "size"),
        mean=("ex_sec_net20", "mean"),
        median=("ex_sec_net20", "median"),
        win=("ex_sec_net20", lambda s: (s > 0).mean()))
    g = g[g.n >= 30].sort_values("mean", ascending=False)
    print(f"{'形态':<4}{'样本':>7}{'均值':>9}{'中位':>9}{'胜率':>8}")
    for k, r in g.iterrows():
        print(f"{k:<4}{r.n:>7,}{r['mean']*100:>8.2f}%{r['median']*100:>8.2f}%"
              f"{r.win*100:>7.1f}%")
    print(f"\n全样本 20 日超额均值 {out.ex_sec_net20.mean()*100:.2f}% "
          f"中位 {out.ex_sec_net20.median()*100:.2f}% "
          f"胜率 {(out.ex_sec_net20>0).mean()*100:.1f}%")


if __name__ == "__main__":
    main()
