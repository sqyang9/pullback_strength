# -*- coding: utf-8 -*-
"""d23_case_trailing.py — 同一批大赢案例，在 5%/8%/12%/20% 四种移动止盈回撤容忍度下的实际出场点"""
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
CASES = os.path.join(OUT, 'case_kline')
DATA = os.path.join(ROOT, '01_data', 'stock_hfq')
H = 60
RED, GREEN, BLUE, ORANGE, GRAY, PURPLE = '#d64545', '#2e9e6b', '#3b6fd4', '#e08a2e', '#8a8a8a', '#8a5cc4'

ev = pd.read_parquet(os.path.join(OUT, 'setup_events_scored.parquet'))
ev['sym_full'] = ev['sym'].str.zfill(6)


def run_case(row, trail, hold=H):
    fl = row[[f'fl{h}' for h in range(1, H + 1)]].to_numpy(float)
    fc = row[[f'fc{h}' for h in range(1, H + 1)]].to_numpy(float)
    fo = row[[f'fo{h}' for h in range(1, H + 1)]].to_numpy(float)
    e, p = float(row['entry']), float(row['pivot'])
    rs = e - p
    stop, hw = p, e
    for h in range(hold):
        cl = fc[h]
        if not np.isfinite(cl):
            break
        lo = fl[h]
        if np.isfinite(lo) and lo < stop:
            op = fo[h]
            px = op if (np.isfinite(op) and op < stop) else stop
            return (px - e) / rs, h + 1, px, 'trail'
        hw = max(hw, cl)
        cand = hw * (1 - trail)
        if cand > stop:
            stop = cand
    j = hold - 1
    while j >= 0 and not np.isfinite(fc[j]):
        j -= 1
    return (fc[j] - e) / rs, j + 1, fc[j], 'time'


# 选样：3-5% 止损内的大赢，跨年份跨股票
pool = ev[(ev['width'] >= .03) & (ev['width'] < .05) & (ev['r60'] >= 6)].copy()
pool = pool.sort_values('r60', ascending=False)
sel, used_y, used_s = [], set(), set()
for _, r in pool.iterrows():
    if r['year'] in used_y or r['sym_full'] in used_s:
        continue
    sel.append(r); used_y.add(r['year']); used_s.add(r['sym_full'])
    if len(sel) == 6:
        break
sel = pd.DataFrame(sel)
print(sel[['sym_full', 'd1', 'width', 'r60']].to_string(index=False))

TRAILS = [(.05, RED, '5%'), (.08, BLUE, '8%'), (.12, GREEN, '12%'), (.20, PURPLE, '20%')]

fig, axes = plt.subplots(2, 3, figsize=(17, 9.5))
for ax, (_, row) in zip(axes.ravel(), sel.iterrows()):
    mkt = 'SH' if row['sym_full'][0] in '69' else 'SZ'
    df = pd.read_parquet(os.path.join(DATA, mkt, f"{row['sym_full']}.parquet"))
    df['d'] = df['date'].astype(str)
    i1 = df.index[df['d'] == row['d1']][0]
    a = max(0, i1 - 25); b = min(len(df) - 1, i1 + 62)
    w = df.iloc[a:b + 1].reset_index(drop=True)
    i1x = i1 - a
    n = len(w); xs = np.arange(n)
    for k in range(n):
        o, c, h, l = w.loc[k, ['open', 'close', 'high', 'low']]
        col = RED if c >= o else GREEN
        ax.vlines(k, l, h, color=col, lw=.7)
        ax.add_patch(Rectangle((k - .3, min(o, c)), .6, abs(c - o) + 1e-9, facecolor=col, edgecolor=col))
    ax.axhline(row['pivot'], color='k', ls='--', lw=1.1, alpha=.6)
    ax.axvline(i1x, color=GRAY, ls=':', lw=1)
    ax.scatter([i1x], [row['entry']], marker='^', s=90, color=ORANGE, zorder=6)
    labs = []
    for tr, col, lab in TRAILS:
        r, d, px, _ = run_case(row, tr)
        ax.scatter([i1x + d], [px], marker='x', s=95, color=col, lw=2.2, zorder=7)
        ax.plot([i1x, i1x + d], [row['entry'], px], color=col, lw=.9, alpha=.45, ls='-')
        labs.append(f'{lab} → {r:+.1f}R')
    ax.set_title(f"{row['sym_full']}  {str(row['d1'])[:10]}\n"
                 f"止损宽度 {row['width']*100:.1f}%   60日满持 {row['r60']:+.1f}R", fontsize=10)
    ax.text(.02, .97, '\n'.join(labs), transform=ax.transAxes, va='top', fontsize=8.4,
            bbox=dict(fc='white', ec='#ccc', alpha=.9), zorder=8)
    ax.grid(color='#eee', lw=.5)
    ax.set_ylabel('价格', fontsize=8)
    ax.tick_params(labelsize=7)

fig.suptitle('同一笔交易，四种移动止盈回撤容忍度的结局（x=出场点）\n'
             '5% 会在第一段正常回撤就被扫出；12-20% 才留得住主升浪', fontsize=13)
fig.tight_layout()
fig.savefig(os.path.join(CASES, 'case_trailing_compare.png'), dpi=145, bbox_inches='tight')
plt.close(fig)

# 逐案例打印表
rows = []
for _, row in sel.iterrows():
    rec = {'股票': row['sym_full'], '日期': str(row['d1'])[:10], '止损宽度%': row['width'] * 100,
           '满持R': row['r60']}
    for tr, _, lab in TRAILS:
        r, d, px, _ = run_case(row, tr)
        rec[f'{lab}R'] = r
        rec[f'{lab}出场日'] = d
    rows.append(rec)
t = pd.DataFrame(rows)
print(t.round(2).to_string(index=False))
t.to_csv(os.path.join(OUT, 'case_trailing_table.csv'), index=False, encoding='utf-8-sig')
print('-> case_trailing_compare.png / case_trailing_table.csv')
