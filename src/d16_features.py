# -*- coding: utf-8 -*-
"""
d16_features.py — 为每个事件构建「信号内生」特征（全部只用 T1 收盘及之前的数据）
目标：在 3-5% 窄止损前提下，找出能提高单笔盈利的条件
"""
import os, sys, glob
import numpy as np
import pandas as pd
from concurrent.futures import ProcessPoolExecutor

sys.stdout.reconfigure(encoding='utf-8', errors='replace')

ROOT = r'E:\00_programing\A股数据\research\pullback_strength'
OUT  = os.path.join(ROOT, '05_breakout_setup')
DATA = os.path.join(ROOT, '01_data', 'stock_hfq')
BUILD = os.path.join(ROOT, '02_build')

ev = pd.read_parquet(os.path.join(OUT, 'setup_events_scored.parquet'))
ev['key'] = ev['sym'].astype(str)
by_sym = {k: g for k, g in ev.groupby('sym')}


def feats_one(args):
    path, keys = args
    df = pd.read_parquet(path)
    dates = pd.to_datetime(df['date']).dt.strftime('%Y-%m-%d').to_numpy()
    didx = {d: k for k, d in enumerate(dates)}
    c = df['close'].to_numpy(np.float64); o = df['open'].to_numpy(np.float64)
    h = df['high'].to_numpy(np.float64); l = df['low'].to_numpy(np.float64)
    v = df['volume'].to_numpy(np.float64); amt = df['amount'].to_numpy(np.float64)
    n = len(c)
    s = pd.Series(c)
    ma5 = s.rolling(5).mean().to_numpy(); ma10 = s.rolling(10).mean().to_numpy()
    ma20 = s.rolling(20).mean().to_numpy(); ma60 = s.rolling(60).mean().to_numpy()
    vol20 = pd.Series(v).rolling(20).mean().to_numpy()
    vol5 = pd.Series(v).rolling(5).mean().to_numpy()
    amt20 = pd.Series(amt).rolling(20).mean().to_numpy()
    prev_c = np.roll(c, 1); prev_c[0] = c[0]
    tr = np.maximum(h - l, np.maximum(np.abs(h - prev_c), np.abs(l - prev_c)))
    atr20 = pd.Series(tr).rolling(20).mean().to_numpy()
    ema12 = s.ewm(span=12, adjust=False).mean().to_numpy()
    ema26 = s.ewm(span=26, adjust=False).mean().to_numpy()
    dif = ema12 - ema26
    dea = pd.Series(dif).ewm(span=9, adjust=False).mean().to_numpy()

    out = []
    for k in keys:
        d0, d1, P = k[0], k[1], k[2]
        i = didx.get(d0); j = didx.get(d1)
        if i is None or j is None or j < 65:
            continue
        # 前高位置（T0 之前 60 根）
        win = h[i - 60:i]
        ph_idx = i - 60 + int(np.argmax(win))
        # 是否创更长周期新高（真正无套牢盘的突破）
        hi250 = np.nanmax(h[max(0, i - 250):i]) if i > 30 else np.nan
        hi_all = np.nanmax(h[:i]) if i > 30 else np.nan
        box_hi = np.nanmax(h[i - 60:i]); box_lo = np.nanmin(l[max(0, i - 60):i])
        r = {'sym': k[3], 'd1': d1,
             'hi250_gap': c[i] / hi250 - 1 if np.isfinite(hi250) else np.nan,
             'new_high250': float(c[i] >= hi250 * .999) if np.isfinite(hi250) else np.nan,
             'new_high_all': float(c[i] >= hi_all * .999) if np.isfinite(hi_all) else np.nan,
             'tests60': int(np.sum(h[i - 60:i] >= P * .97)),
             'box_h60': (box_hi - box_lo) / box_lo if box_lo > 0 else np.nan,
             'pos_in_box': (c[i] - box_lo) / (box_hi - box_lo) if box_hi > box_lo else np.nan,
             'ret60_pre': c[j] / c[j - 60] - 1,
             'ret120_pre': c[j] / c[j - 120] - 1 if j >= 120 else np.nan,
             'ma20_gap': c[j] / ma20[j] - 1 if np.isfinite(ma20[j]) else np.nan,
             'ma60_gap': c[j] / ma60[j] - 1 if np.isfinite(ma60[j]) else np.nan,
             'ma20_slope10': ma20[j] / ma20[j - 10] - 1 if np.isfinite(ma20[j - 10]) else np.nan,
             'ma_align': float(c[j] > ma5[j] > ma10[j] > ma20[j]),
             'vol5_20': vol5[j] / vol20[j] if vol20[j] > 0 else np.nan,
             'atr_pct': atr20[j] / c[j],
             'pull_depth': l[j] / P - 1,                 # 回踩最低点高于前高的幅度
             'ph_age': j - ph_idx,                       # 前高距入场日
             'brk_gain': c[i] / P - 1,                   # 突破当日超过前高幅度
             'brk_vol': v[i] / vol20[i] if vol20[i] > 0 else np.nan,
             'brk_body': c[i] / o[i] - 1,
             't1_range': (h[j] - l[j]) / c[j],
             't1_body': c[j] / o[j] - 1,
             't1_up': float(c[j] > o[j]),
             't0_t1_gain': c[j] / c[i] - 1,              # 突破后到入场又涨多少
             'vol_shrink': v[j] / v[i] if v[i] > 0 else np.nan,
             'macd_hist': (dif[j] - dea[j]) / c[j],
             'dif_slope3': (dif[j] - dif[j - 3]) / c[j],
             'dif_pct': dif[j] / c[j],
             'amt20_log': np.log10(amt20[j] + 1),
             'price_log': np.log10(c[j]),
             'up_days5': int(np.sum(np.diff(c[j - 5:j + 1]) > 0)),
             }
        out.append(r)
    return out


def main():
    keys_by_file = {}
    for path in sorted(glob.glob(os.path.join(DATA, 'SH', '*.parquet')) +
                       glob.glob(os.path.join(DATA, 'SZ', '*.parquet'))):
        sym = os.path.basename(path).replace('.parquet', '')
        g = by_sym.get(sym)
        if g is None:
            continue
        keys_by_file[path] = [(r['d0'], r['d1'], r['pivot'], r['sym']) for _, r in g.iterrows()]
    print(f'待处理股票 {len(keys_by_file)} 只，事件 {sum(len(v) for v in keys_by_file.values())} 个')
    rows = []
    with ProcessPoolExecutor(max_workers=8) as ex:
        for k, res in enumerate(ex.map(feats_one, list(keys_by_file.items()), chunksize=32), 1):
            rows.extend(res)
            if k % 1500 == 0:
                print(f'  {k}')
    f = pd.DataFrame(rows)
    print('特征表', f.shape)

    # 截面特征：当日共振数
    cnt = ev.groupby('d1').size().rename('n_sig')
    f = f.merge(cnt, left_on='d1', right_index=True, how='left')

    # 基准环境
    b = pd.read_parquet(os.path.join(ROOT, '01_data', 'benchmark.parquet'))
    b = b[b['bench'] == 'mkt'].copy()
    b['date'] = pd.to_datetime(b['date']).dt.strftime('%Y-%m-%d')
    bc = b['close'].to_numpy(float)
    b['bench_ma20_gap'] = bc / pd.Series(bc).rolling(20).mean().to_numpy() - 1
    b['bench_ret20'] = bc / pd.Series(bc).shift(20).to_numpy() - 1
    b['bench_ret60'] = bc / pd.Series(bc).shift(60).to_numpy() - 1
    f = f.merge(b[['date', 'bench_ma20_gap', 'bench_ret20', 'bench_ret60']],
                left_on='d1', right_on='date', how='left').drop(columns=['date'])

    # 板块强度
    ss = pd.read_parquet(os.path.join(BUILD, 'sector_strength.parquet'))
    ss['date'] = pd.to_datetime(ss['date']).dt.strftime('%Y-%m-%d')
    smap = pd.read_parquet(os.path.join(ROOT, '01_data', 'stock_sector.parquet'))
    smap['sym'] = smap['code'].astype(str)
    f = f.merge(smap[['sym', 'sector']], on='sym', how='left')
    f = f.merge(ss[['date', 'sector', 'ret20', 'ret60', 'rank_pct']],
                left_on=['d1', 'sector'], right_on=['date', 'sector'], how='left')
    f = f.rename(columns={'ret20': 'sec_ret20', 'ret60': 'sec_ret60', 'rank_pct': 'sec_rank'})
    f['rs_vs_sec'] = f['ret60_pre'] - f['sec_ret60']
    f['rs_vs_bench'] = f['ret60_pre'] - f['bench_ret60']

    # 合并回事件表关键字段
    key = ev[['sym', 'd1', 'width', 'r20', 'r60', 'stop_day', 'year', 'pivot', 'entry',
              'vol_ratio', 'tr_ratio', 'atr5_ratio', 'days_wait']]
    f = f.merge(key, on=['sym', 'd1'], how='left', suffixes=('', '_ev'))
    fp = os.path.join(BUILD, 'features.parquet')
    f.to_parquet(fp)
    print('保存 ->', fp, f.shape)
    print(f.isna().mean().sort_values(ascending=False).head(8).round(3).to_string())


if __name__ == '__main__':
    main()
