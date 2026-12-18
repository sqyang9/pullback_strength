# -*- coding: utf-8 -*-
"""
d36_case_forms.py — 母题四个维度的形态对照案例K线（目标组 vs 对比组各1例）
  D5 箱体窄<22% vs 宽   D3 缩量深 vs 浅   D4 回踩浅 vs 深   D1 强板块 vs 弱板块
"""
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
DATA = os.path.join(ROOT, '01_data', 'stock_hfq')
RED, GREEN, BLUE = '#d64545', '#2e9e6b', '#3b6fd4'

ev = pd.read_parquet(os.path.join(OUT, 'setup_events_scored.parquet'))
fe = pd.read_parquet(os.path.join(ROOT, '02_build', 'features.parquet'))
df = ev.merge(fe[['sym', 'd1', 'sec_rank', 'vol_shrink', 'pull_depth', 'box_h60']],
              on=['sym', 'd1'], how='left')
df['sym_full'] = df['sym'].astype(str).str.zfill(6)
df['year'] = pd.to_numeric(df['year'], errors='coerce')
df['mkt'] = np.where(df['sym_full'].str[0].isin(['6', '9']), 'SH', 'SZ')
print('vol_shrink 分位:', df['vol_shrink'].quantile([.1, .25, .5, .75]).round(2).to_dict())
print('pull_depth 分位:', df['pull_depth'].quantile([.1, .25, .5, .75, .9]).round(3).to_dict())


def pick(mask, win=True, min_r=2.0):
    """目标组选赢单，对比组选止损单；近年、金额适中优先"""
    s = df[mask & np.isfinite(df['box_h60'])].copy()
    s = s[s['year'] >= 2019]
    if win:
        s = s[s['r60'] >= min_r]
        s = s.sort_values(['r60'], ascending=False)
    else:
        s = s[(s['r60'] <= -0.9)]
        s = s.sort_values('year')
    for _, r in s.iterrows():
        if r['sym_full'] in USED or r['year'] in USEDY:
            continue
        USED.add(r['sym_full']); USEDY.add(r['year'])
        return r
    return None


USED, USEDY = set(), set()
CASES = [
    ('D5 箱体窄<22%（目标组）', pick((df['box_h60'] < .22), True), 'box_h60'),
    ('D5 箱体宽>30%（对比组）', pick((df['box_h60'] > .30), False), 'box_h60'),
    ('D3 缩量深≤0.35（目标组）', pick((df['vol_shrink'] <= .35), True), 'vol_shrink'),
    ('D3 缩量浅≥0.7（对比组）', pick((df['vol_shrink'] >= .70), False), 'vol_shrink'),
    ('D4 回踩深·接近前高（右尾型）', pick((df['pull_depth'] <= df['pull_depth'].quantile(.25)), True, 4.0), 'pull_depth'),
    ('D4 回踩浅·远在前高上方（高胜率型）', pick((df['pull_depth'] >= df['pull_depth'].quantile(.75)), True, 1.0), 'pull_depth'),
    ('D1 强板块前20%（目标组）', pick((df['sec_rank'] <= .20), True), 'sec_rank'),
    ('D1 弱板块后20%（对比组）', pick((df['sec_rank'] >= .80), False), 'sec_rank'),
]

fig, axes = plt.subplots(4, 2, figsize=(17, 19))
for ax, (title, row, fld) in zip(axes.flat, CASES):
    if row is None:
        ax.axis('off'); ax.set_title(title + '（无样本）'); continue
    fp = os.path.join(DATA, row['mkt'], f"{row['sym_full']}.parquet")
    w0 = pd.read_parquet(fp)
    w0['d'] = w0['date'].astype(str)
    i0 = w0.index[w0['d'] == row['d0']][0]
    i1 = w0.index[w0['d'] == row['d1']][0]
    a, b = max(0, i0 - 45), min(len(w0) - 1, i1 + 45)
    w = w0.iloc[a:b + 1].reset_index(drop=True)
    n = len(w); i0x, i1x = i0 - a, i1 - a
    P, E, R = row['pivot'], row['entry'], row['r60']
    for k in range(n):
        o, c, h, l = w.loc[k, ['open', 'close', 'high', 'low']]
        col = RED if c >= o else GREEN
        ax.vlines(k, l, h, color=col, lw=.6)
        ax.add_patch(Rectangle((k - .3, min(o, c)), .6, abs(c - o) + 1e-9,
                               facecolor=col, edgecolor=col))
    ax.axhline(P, color=RED, ls='--', lw=1.4)
    ax.scatter([i1x], [E], marker='^', s=90, color=BLUE, zorder=5)
    ax.axvspan(i0x, i1x, color='#fff3cd', alpha=.5)
    v = row[fld]
    vtxt = f'{v*100:.0f}%' if fld != 'pull_depth' else f'{v*100:.1f}%'
    res = f'60日R={R:+.1f}' if R > -0.9 else f'止损({int(row["stop_day"])}日)'
    ax.set_title(f'{title}   {row["sym_full"]} {row["d1"]}  [{fld}={vtxt}]  {res}',
                 fontsize=11)
    ax.plot(np.arange(n), w['close'].rolling(20).mean(), color='#e08b2e', lw=1, alpha=.75)
    ax.grid(color='#eee', lw=.5)
    ax.tick_params(labelsize=8)
    step = max(1, n // 6)
    ax.set_xticks(np.arange(n)[::step])
    ax.set_xticklabels(w['d'].iloc[::step], rotation=25, fontsize=7)
fig.suptitle('fig34 母题四维度的形态对照案例（黄区=突破→压缩等待区，虚线=前高/止损）', fontsize=13)
fig.tight_layout(rect=(0, 0, 1, .97))
fig.savefig(os.path.join(OUT, 'figs', 'fig34_forms_cases.png'), dpi=125)
print('saved fig34_forms_cases.png')
