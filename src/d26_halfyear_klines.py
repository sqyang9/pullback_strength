# -*- coding: utf-8 -*-
"""d26_halfyear_klines.py — 2022H2 九笔交易逐笔K线：前高止损 + 移动止盈轨迹 + 出场点"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei']
plt.rcParams['axes.unicode_minus'] = False

ROOT = r'E:\00_programing\A股数据\research\pullback_strength'
OUT = os.path.join(ROOT, '05_breakout_setup')
FIG = os.path.join(OUT, 'figs')
SUB = os.path.join(OUT, 'case_kline', 'halfyear_2022H2')
DATA = os.path.join(ROOT, '01_data', 'stock_hfq')
os.makedirs(SUB, exist_ok=True)
H = 60
RED, GREEN, BLUE, ORANGE, GRAY, PURPLE = '#d64545', '#2e9e6b', '#3b6fd4', '#e08a2e', '#8a8a8a', '#8a5cc4'

T = pd.read_csv(os.path.join(OUT, 'halfyear_2022H2_trades.csv'), dtype={'sym': str})
T['din'] = pd.to_datetime(T['din']); T['dout'] = pd.to_datetime(T['dout'])
T = T.sort_values('din').reset_index(drop=True)

ev = pd.read_parquet(os.path.join(OUT, 'setup_events_scored.parquet'))
ev['sym_full'] = ev['sym'].str.zfill(6)


def detail(row):
    fl = row[[f'fl{h}' for h in range(1, H + 1)]].to_numpy(float)
    fc = row[[f'fc{h}' for h in range(1, H + 1)]].to_numpy(float)
    fo = row[[f'fo{h}' for h in range(1, H + 1)]].to_numpy(float)
    e, p = float(row['entry']), float(row['pivot'])
    rs = e - p
    stop, hw = p, e
    stops = [p]
    for h in range(H):
        cl = fc[h]
        if not np.isfinite(cl):
            break
        lo = fl[h]
        if np.isfinite(lo) and lo < stop:
            op = fo[h]
            px = op if (np.isfinite(op) and op < stop) else stop
            return (px - e) / rs, h + 1, px, stops
        hw = max(hw, cl)
        stop = max(stop, hw * .85)
        stops.append(stop)
    j = H - 1
    while j >= 0 and not np.isfinite(fc[j]):
        j -= 1
    return (fc[j] - e) / rs, j + 1, fc[j], stops


def draw(ax, sym, din, rec):
    mkt = 'SH' if sym[0] in '69' else 'SZ'
    df = pd.read_parquet(os.path.join(DATA, mkt, f'{sym}.parquet'))
    df['d'] = df['date'].astype(str)
    i1 = df.index[df['d'] == din][0]
    hold = int(rec['hold'])
    a = max(0, i1 - 26); b = min(len(df) - 1, i1 + hold + 12)
    w = df.iloc[a:b + 1].reset_index(drop=True)
    i1x = i1 - a; n = len(w)
    for k in range(n):
        o, c, hi, lo = w.loc[k, ['open', 'close', 'high', 'low']]
        col = RED if c >= o else GREEN
        ax.vlines(k, lo, hi, color=col, lw=.7)
        ax.add_patch(Rectangle((k - .3, min(o, c)), .6, abs(c - o) + 1e-9, facecolor=col, edgecolor=col))
    p = rec['pivot']; e = rec['entry']
    ax.axhline(p, color='k', ls='--', lw=1.1, alpha=.7)
    ax.axvspan(i1x - 1, i1x, color='#fff3cd', alpha=.5, zorder=0)
    stops = rec['stops']
    xs = np.arange(i1x, i1x + len(stops))
    ax.plot(xs, stops, color=PURPLE, lw=1.9, zorder=6)
    ax.fill_between(xs, p, stops, color=PURPLE, alpha=.10, zorder=1)
    ax.scatter([i1x], [e], marker='^', s=110, color=BLUE, zorder=7, edgecolor='white', lw=.9)
    ixo = i1x + hold
    ax.scatter([ixo], [rec['exit']], marker='X', s=130, color='black', zorder=8, edgecolor='white', lw=.9)
    c = RED if rec['R'] > 0 else GREEN
    ax.set_title(f"{sym}   {din[:10]} → {str(rec['dout'])[:10]}   "
                 f"{rec['R']:+.1f}R ({rec['R']*rec['width']*100:+.1f}%)   {hold}日",
                 fontsize=10.5, color=c, pad=5)
    ax.text(.02, .96, f"止损宽 {rec['width']*100:.1f}%", transform=ax.transAxes, fontsize=8.5,
            va='top', color='#444', bbox=dict(fc='white', ec='#ddd', alpha=.85))
    ax.grid(color='#eee', lw=.5)
    ax.tick_params(labelsize=6.5)
    step = max(1, n // 6)
    ax.set_xticks(np.arange(0, n, step))
    ax.set_xticklabels(w['d'].iloc[::step], rotation=28, fontsize=6.5)
    return ax


fig, axes = plt.subplots(3, 3, figsize=(18.5, 13.5))
for ax, (_, tr) in zip(axes.ravel(), T.iterrows()):
    row = ev[(ev['sym_full'] == tr['sym']) & (ev['d1'].astype(str).str.startswith(str(tr['din'])[:10]))].iloc[0]
    R, hold, px, stops = detail(row)
    rec = {'R': R, 'hold': hold, 'exit': px, 'stops': stops,
           'pivot': float(row['pivot']), 'entry': float(row['entry']), 'width': float(row['width']),
           'dout': tr['dout']}
    draw(ax, tr['sym'], str(tr['din'])[:10], rec)
    # 单图另存
    f2, a2 = plt.subplots(figsize=(11, 6))
    draw(a2, tr['sym'], str(tr['din'])[:10], rec)
    f2.tight_layout()
    f2.savefig(os.path.join(SUB, f"{tr['sym']}_{str(tr['din'])[:10]}.png"), dpi=140)
    plt.close(f2)
    print(tr['sym'], str(tr['din'])[:10], 'R=%.2f' % R, 'hold=%d' % hold)

fig.suptitle('2022H2 九笔交易逐笔K线：黑虚线=前高止损  紫线=移动止盈(最高收盘×0.85)  ▲入场  X出场',
             fontsize=14, y=.995)
fig.tight_layout(rect=[0, 0, 1, .975])
fig.savefig(os.path.join(FIG, 'fig26_2022H2_klines.png'), dpi=140, bbox_inches='tight')
plt.close(fig)
print('-> fig26_2022H2_klines.png + 单图目录', SUB)
