# -*- coding: utf-8 -*-
"""d12_case_kline.py — 突破-回踩-压缩形态案例K线（标注前高/突破日/压缩区/入场/止损）"""
import os, sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

sys.stdout.reconfigure(encoding='utf-8', errors='replace')
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei']
plt.rcParams['axes.unicode_minus'] = False

ROOT = r'E:\00_programing\A股数据\research\pullback_strength'
OUT  = os.path.join(ROOT, '05_breakout_setup')
CASES = os.path.join(OUT, 'case_kline'); os.makedirs(CASES, exist_ok=True)
DATA = os.path.join(ROOT, '01_data', 'stock_hfq')

RED, GREEN, BLUE = '#d64545', '#2e9e6b', '#3b6fd4'

ev = pd.read_parquet(os.path.join(OUT, 'setup_events_scored.parquet'))
ev['sym_full'] = ev['sym'].str.zfill(6)
ev['mkt'] = np.where(ev['sym_full'].str[0].isin(['6', '9']), 'SH', 'SZ')

# 12个大赢家（R60>=3.5，宽度<=10%），去重股票与年份
win = ev[(ev['r60'] >= 3.5) & (ev['width'] <= .10)].copy()
win['score'] = win['r60'] / win['width'].clip(lower=.02)
winners = (win.sort_values('r60', ascending=False)
              .drop_duplicates('sym_full').drop_duplicates('year').head(12))

# 6个普通赢家（0.3R < R60 < 2.5R）——按目标R档位逐个挑选，年份与股票不重复
normal = ev[(ev['r60'] > 0.3) & (ev['r60'] < 2.5) & (ev['width'] <= .12)].copy()
picked, used_y, used_s = [], set(), set()
for t in [0.5, 0.8, 1.2, 1.6, 2.0, 2.4]:
    c = normal[(~normal['year'].isin(used_y)) & (~normal['sym_full'].isin(used_s))].copy()
    if c.empty:
        break
    c['dist'] = (c['r60'] - t).abs()
    r = c.sort_values('dist').iloc[0]
    picked.append(r); used_y.add(r['year']); used_s.add(r['sym_full'])
normals = pd.DataFrame(picked)

# 6个止损案例：早/中/晚三个时段各2个（宽度<=12%），跨股票去重
los_pool = ev[(ev['stop_day'] > 0) & (ev['width'] <= .12)].copy()
def pick(df, n=2):
    return df.drop_duplicates('year').drop_duplicates('sym_full').head(n)
l_early = pick(los_pool[los_pool['stop_day'] <= 3].sort_values('stop_day'))
l_mid   = pick(los_pool[(los_pool['stop_day'] > 3) & (los_pool['stop_day'] <= 12)].sort_values('stop_day'))
l_late  = pick(los_pool[los_pool['stop_day'] > 12].sort_values('stop_day'))
losers = pd.concat([l_early, l_mid, l_late]).drop_duplicates('sym_full').head(6)

def draw(row, tag):
    mkt = 'SH' if row['mkt'] == 'SH' else 'SZ'
    fp = os.path.join(DATA, mkt, f"{row['sym_full']}.parquet")
    df = pd.read_parquet(fp)
    df['d'] = df['date'].astype(str)
    i0 = df.index[df['d'] == row['d0']][0]
    i1 = df.index[df['d'] == row['d1']][0]
    a = max(0, i0 - 55); b = min(len(df) - 1, i1 + 65)
    w = df.iloc[a:b + 1].reset_index(drop=True)
    n = len(w)
    xs = np.arange(n)
    i0x, i1x = i0 - a, i1 - a
    P = row['pivot']; E = row['entry']

    fig, (ax, axv) = plt.subplots(2, 1, figsize=(13, 7.5), sharex=True,
                                  gridspec_kw={'height_ratios': [3.2, 1]})
    for k in range(n):
        o, c, h, l = w.loc[k, ['open', 'close', 'high', 'low']]
        col = RED if c >= o else GREEN
        ax.vlines(k, l, h, color=col, lw=.8)
        ax.add_patch(Rectangle((k - .32, min(o, c)), .64, abs(c - o) + 1e-9,
                               facecolor=col, edgecolor=col))
        axv.bar(k, w.loc[k, 'volume'] / 1e6, color=col, width=.64)
    # 前高=止损线
    ax.axhline(P, color=RED, ls='--', lw=1.8)
    ax.text(n - 1, P, f' 前高/止损 {P:.2f}', color=RED, fontsize=11, va='bottom', ha='right')
    # 突破日、设置日标注
    ax.annotate('T0 收盘突破', (i0x, w.loc[i0x, 'close']), xytext=(i0x - 14, w.loc[i0x, 'close'] * 1.06),
                fontsize=11, arrowprops=dict(arrowstyle='->', color='#555'))
    ax.scatter([i1x], [E], marker='^', s=130, color=BLUE, zorder=5)
    ax.annotate(f"T1 压缩入场 {E:.2f}\n止损宽度 {(E-P)/P*100:.1f}%",
                (i1x, E), xytext=(i1x + 3, E * 0.93), fontsize=11, color=BLUE,
                arrowprops=dict(arrowstyle='->', color=BLUE))
    ax.axvspan(i0x, i1x, color='#fff3cd', alpha=.45)
    axv.axvspan(i0x, i1x, color='#fff3cd', alpha=.45)
    axv.annotate('缩量压缩区', ((i0x + i1x) / 2, axv.get_ylim()[1] * .8),
                 ha='center', fontsize=10, color='#8a6d1a')
    # 结果标注
    r = row['r60']
    if r > 0:
        ax.set_title(f"[{tag}] {row['sym_full']}  {row['d1']}  60日R={r:+.1f}  "
                     f"{'大赢：新的一浪' if r >= 3 else '小赢'}", fontsize=13)
    else:
        ax.set_title(f"[{tag}] {row['sym_full']}  {row['d1']}  入场后{int(row['stop_day'])}日触发止损（-1R）",
                     fontsize=13)
    ma20 = w['close'].rolling(20).mean()
    ax.plot(xs, ma20, color='#e08b2e', lw=1.2, alpha=.8, label='MA20')
    ax.legend(loc='upper left', fontsize=9)
    ax.grid(color='#eee', lw=.5); axv.grid(color='#eee', lw=.5)
    ax.set_ylabel('价格（后复权）'); axv.set_ylabel('成交量(百万)')
    step = max(1, n // 9)
    axv.set_xticks(xs[::step]); axv.set_xticklabels(w['d'].iloc[::step], rotation=30, fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(CASES, f'case_{tag}.png'), dpi=140)
    plt.close(fig)
    print(tag, row['sym_full'], row['d1'], 'R60=%.1f' % r)

for i, (_, row) in enumerate(winners.iterrows(), 1):
    draw(row, f'win{i:02d}')
for i, (_, row) in enumerate(normals.iterrows(), 1):
    draw(row, f'normal{i:02d}')
for i, (_, row) in enumerate(losers.iterrows(), 1):
    draw(row, f'loss{i:02d}')
print('案例图完成 ->', CASES)
