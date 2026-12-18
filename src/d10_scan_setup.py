# -*- coding: utf-8 -*-
"""
d10_scan.py — 突破-回踩-压缩-窄止损形态扫描（用户指定形态，唯一研究对象）

形态结构（全部按用户口头定义）：
  T0 突破日：收盘价站上前60日最高价（fresh breakout：前一日收盘未在前高上方，
             排除连续创新高的重复事件）
  P  前高   ：突破前60日的最高 high（水平线，即未来止损位）
  T1 设置日 ：T0+1 .. T0+25 中第一个同时满足：
      (1) 回踩动作：期间出现过 low < close(T0)（回到突破日收盘之下）
      (2) 结构未坏：期间所有 low >= P（一旦触及前高=止损位，结构作废）
      (3) 仍站在前高上：close(T1) > P
      (4) 缩量：vol(T1) <= 0.75 × 20日均量
      (5) 波动率压缩：TR(T1) <= 0.70 × ATR20 且 ATR5(T1) <= 0.85 × ATR20
      (6) 止损宽度 (close(T1)-P)/P >= 0.3%
  入场：T1 收盘（尾盘确认压缩后买入）
  止损：P（前高水平线）
  前瞻：T1+1 .. T1+60 逐日路径（用于带止损的R倍数模拟）
"""
import os, glob
import numpy as np
import pandas as pd
from concurrent.futures import ProcessPoolExecutor

ROOT = r'E:\00_programing\A股数据\research\pullback_strength'
DATA = os.path.join(ROOT, '01_data', 'stock_hfq')
OUT  = os.path.join(ROOT, '05_breakout_setup')
os.makedirs(OUT, exist_ok=True)

L, W, H = 60, 25, 60          # 前高回看 / 等待窗口 / 前瞻天数
VOLR, ATR5R, TRR = 0.75, 0.85, 0.70
MINW = 0.003

def scan_one(fp):
    df = pd.read_parquet(fp)
    n = len(df)
    if n < L + 30:
        return []
    close = df['close'].to_numpy(np.float64)
    high  = df['high'].to_numpy(np.float64)
    low   = df['low'].to_numpy(np.float64)
    vol   = df['volume'].to_numpy(np.float64)
    dates = df['date'].astype(str).to_numpy()
    sym   = str(df['symbol'].iloc[0])

    # 前高：rolling 60日最高high，取前一日值（严格只用T0之前60根K线）
    rmax = pd.Series(high).rolling(L).max().to_numpy()
    prior_high = np.full(n, np.nan); prior_high[L:] = rmax[L-1:-1]      # prior_high[i]=max(high[i-L..i-1])
    prev_ph    = np.full(n, np.nan); prev_ph[L+1:] = rmax[L:-1]         # prev_ph[i]=prior_high[i-1]=max(high[i-L-1..i-2])

    # TR / ATR
    tr = np.empty(n); tr[0] = high[0] - low[0]
    pc = close[:-1]
    tr[1:] = np.maximum(high[1:] - low[1:],
             np.maximum(np.abs(high[1:] - pc), np.abs(low[1:] - pc)))
    atr20 = pd.Series(tr).rolling(20).mean().to_numpy()
    atr5  = pd.Series(tr).rolling(5).mean().to_numpy()
    vol20 = pd.Series(vol).rolling(20).mean().to_numpy()

    # fresh breakout：今日收盘破前高 & 昨日收盘未站上前高（排除同一波连续新高重复计数）
    breakout = np.zeros(n, bool)
    breakout[L+1:] = (close[L+1:] > prior_high[L+1:]) & (close[L:-1] <= prev_ph[L+1:])

    # MACD（指数加权，严格因果：EMA只用当期及过去数据）
    se = pd.Series(close)
    ema12 = se.ewm(span=12, adjust=False).mean().to_numpy()
    ema26 = se.ewm(span=26, adjust=False).mean().to_numpy()
    dif = ema12 - ema26
    dea = pd.Series(dif).ewm(span=9, adjust=False).mean().to_numpy()

    events = []
    for i in np.flatnonzero(breakout):
        P = prior_high[i]
        if not np.isfinite(P):
            continue
        end = min(i + W, n - 1)
        for j in range(i + 1, end + 1):
            if low[j] < P:                     # 触及止损位，结构作废
                break
            if low[i+1:j+1].min() >= close[i]: # 还没回踩到位
                continue
            if not (close[j] > P):
                continue
            if not np.isfinite(vol20[j]) or not np.isfinite(atr20[j]) or not np.isfinite(atr5[j]):
                continue
            if vol[j] > VOLR * vol20[j]:
                continue
            if tr[j] > TRR * atr20[j] or atr5[j] > ATR5R * atr20[j]:
                continue
            entry = close[j]
            width = (entry - P) / P
            if width < MINW:
                continue
            # 前瞻 H 日路径
            k_end = min(j + H, n - 1)
            fl = np.full(H, np.nan); fc = np.full(H, np.nan); fo = np.full(H, np.nan)
            m = k_end - j
            fl[:m] = low[j+1:j+1+m]; fc[:m] = close[j+1:j+1+m]; fo[:m] = np.nan
            if j + 1 <= k_end:
                fo[:m] = df['open'].to_numpy(np.float64)[j+1:j+1+m]
            events.append({
                'sym': sym, 'd0': dates[i], 'd1': dates[j],
                'pivot': P, 'entry': entry, 'close_t0': close[i],
                'width': width, 'days_wait': j - i,
                'vol_ratio': vol[j] / vol20[j], 'tr_ratio': tr[j] / atr20[j],
                'atr5_ratio': atr5[j] / atr20[j],
                'low_t1': low[j], 'atr20_t1': atr20[j],
                'dif_t1': dif[j], 'dea_t1': dea[j],
                'atr5_ratio': atr5[j] / atr20[j],
                'fut_low': fl, 'fut_close': fc, 'fut_open': fo,
            })
            break                              # 每次突破只取第一个设置日
    return events

def main():
    files = sorted(glob.glob(os.path.join(DATA, 'SH', '*.parquet')) +
                   glob.glob(os.path.join(DATA, 'SZ', '*.parquet')))
    print(f'扫描 {len(files)} 只股票 ...')
    all_ev = []
    with ProcessPoolExecutor(max_workers=8) as ex:
        for k, evs in enumerate(ex.map(scan_one, files, chunksize=64), 1):
            all_ev.extend(evs)
            if k % 1000 == 0:
                print(f'  {k}/{len(files)}，事件 {len(all_ev)}')
    rows = []
    for e in all_ev:
        fl = e.pop('fut_low'); fc = e.pop('fut_close'); fo = e.pop('fut_open')
        for h in range(H):
            e[f'fl{h+1}'] = fl[h]; e[f'fc{h+1}'] = fc[h]; e[f'fo{h+1}'] = fo[h]
        rows.append(e)
    out = pd.DataFrame(rows)
    # 同一股票的同一入场日只计一次（避免同一波突破被多个T0重复计入）
    out = out.drop_duplicates(['sym', 'd1']).reset_index(drop=True)
    fp = os.path.join(OUT, 'setup_events.parquet')
    out.to_parquet(fp)
    print(f'事件总数 {len(out)}，来自 {out["sym"].nunique()} 只股票 -> {fp}')
    print(out[['width','days_wait','vol_ratio','tr_ratio']].describe().round(3))

if __name__ == '__main__':
    main()
