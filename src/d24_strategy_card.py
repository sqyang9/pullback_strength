# -*- coding: utf-8 -*-
"""d24_strategy_card.py — 最终策略一页纸：K线标注 ①~⑦ + 参数 + 三种结局概率"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyBboxPatch

plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei']
plt.rcParams['axes.unicode_minus'] = False

ROOT = r'E:\00_programing\A股数据\research\pullback_strength'
OUT = os.path.join(ROOT, '05_breakout_setup')
FIG = os.path.join(OUT, 'figs')
DATA = os.path.join(ROOT, '01_data', 'stock_hfq')
H = 60
RED, GREEN, BLUE, ORANGE, GRAY, PURPLE = '#d64545', '#2e9e6b', '#3b6fd4', '#e08a2e', '#8a8a8a', '#8a5cc4'

ev = pd.read_parquet(os.path.join(OUT, 'setup_events_scored.parquet'))
ev['sym_full'] = ev['sym'].str.zfill(6)
row = ev[(ev['sym_full'] == '601010') & (ev['d1'].astype(str).str.startswith('2015-01-08'))].iloc[0]

df = pd.read_parquet(os.path.join(DATA, 'SH', '601010.parquet'))
df['d'] = df['date'].astype(str)
i0 = df.index[df['d'] == row['d0']][0]
i1 = df.index[df['d'] == row['d1']][0]
a, b = max(0, i0 - 48), min(len(df) - 1, i1 + 62)
w = df.iloc[a:b + 1].reset_index(drop=True)
i0x, i1x, n = i0 - a, i1 - a, len(w)

# 移动止盈15%的出场点
fl = row[[f'fl{h}' for h in range(1, H + 1)]].to_numpy(float)
fc = row[[f'fc{h}' for h in range(1, H + 1)]].to_numpy(float)
fo = row[[f'fo{h}' for h in range(1, H + 1)]].to_numpy(float)
E, P = float(row['entry']), float(row['pivot'])
rs = E - P
stop, hw = P, E
hw_path, stop_path = [], []
exit_h = exit_px = None
for h in range(H):
    cl = fc[h]
    if not np.isfinite(cl):
        break
    lo = fl[h]
    if np.isfinite(lo) and lo < stop:
        op = fo[h]
        exit_px = op if (np.isfinite(op) and op < stop) else stop
        exit_h = h + 1
        break
    hw = max(hw, cl)
    stop = max(stop, hw * .85)
    hw_path.append(hw); stop_path.append(stop)
if exit_h is None:
    exit_h, exit_px = H, fc[H - 1]
R_final = (exit_px - E) / rs

fig = plt.figure(figsize=(17.5, 11.2))
gs = fig.add_gridspec(2, 2, width_ratios=[1.45, 1], height_ratios=[2.5, 1],
                      hspace=.26, wspace=.13)
ax = fig.add_subplot(gs[0, 0])
axr = fig.add_subplot(gs[0, 1]); axr.axis('off')
axb = fig.add_subplot(gs[1, :])

# ---------- K线 ----------
for k in range(n):
    o, c, hi, lo = w.loc[k, ['open', 'close', 'high', 'low']]
    col = RED if c >= o else GREEN
    ax.vlines(k, lo, hi, color=col, lw=.7)
    ax.add_patch(Rectangle((k - .3, min(o, c)), .6, abs(c - o) + 1e-9, facecolor=col, edgecolor=col))

ax.axvspan(i0x, i1x, color='#fff3cd', alpha=.5, zorder=0)
ax.axhline(P, color='k', ls='--', lw=1.3, alpha=.75, zorder=4)
ys = np.arange(i1x + 1, i1x + 1 + len(stop_path))
ax.plot(ys, stop_path, color=PURPLE, lw=2.2, zorder=5, label='移动止盈线（最高收盘×0.85）')
ax.fill_between(ys, P, stop_path, color=PURPLE, alpha=.12, zorder=1)
ax.scatter([i0x], [w.loc[i0x, 'close']], marker='o', s=110, color=ORANGE, zorder=7, edgecolor='white', lw=1.2)
ax.scatter([i1x], [E], marker='^', s=190, color=BLUE, zorder=7, edgecolor='white', lw=1.2)
if exit_h:
    ax.scatter([i1x + exit_h], [exit_px], marker='X', s=210, color='black', zorder=8, edgecolor='white', lw=1.2)

# 编号标注
ann = [
    (i0x - 3, w.loc[i0x, 'close'] * 1.24, '① 突破前高·不追', ORANGE),
    ((i0x + i1x) / 2 - 6, w.loc[max(0, i0x - 6):i0x]['low'].min() * .955, '② 缩量压缩', '#8a6d1a'),
    (i1x + 8, E * 1.155, '③ 压缩末端入场（T1收盘）', BLUE),
    (n * .44, P * .955, '④ 止损=前高，宽度3~5%', RED),
    (i1x + len(stop_path) * .55, stop_path[int(len(stop_path) * .55)] * .90, '⑤ 止损随最高收盘上移15%', PURPLE),
    (i1x + exit_h - 6, exit_px * .90, f'⑥ 回落15%出场  {R_final:+.0f}R', 'black'),
]
for x, y, t, c in ann:
    ax.annotate(t, (x, y), fontsize=10.5, color=c, ha='center',
                bbox=dict(fc='white', ec=c, alpha=.88, lw=.8, boxstyle='round,pad=.3'), zorder=9)
ax.set_title('这套形态在图上长什么样（601010 · 2015-01，止损4.9% → 移动止盈15% 拿到 +85.8R）',
             fontsize=13.5, pad=10)
ax.set_ylabel('价格（后复权）')
ax.set_xlim(-1, n)
ax.grid(color='#eee', lw=.5)
ax.tick_params(labelsize=8)
step = max(1, n // 10)
ax.set_xticks(np.arange(0, n, step))
ax.set_xticklabels(w['d'].iloc[::step], rotation=30, fontsize=8)

# ---------- 参数卡 ----------
axr.add_patch(FancyBboxPatch((.02, .02), .96, .96, boxstyle='round,pad=.012',
                             fc='#fbfbfd', ec='#ccd', lw=1.2, transform=axr.transAxes))
txt = [
    ('最终策略（唯一推荐组合）', 'k', 15, 'bold'),
    ('', 'k', 6, 'normal'),
    ('入场 5 条件（全部满足才做）', BLUE, 12, 'bold'),
    ('1  60日内有前高，今日收盘首次站上', 'k', 10.5, 'normal'),
    ('2  不追突破，等回踩 3~30 日', 'k', 10.5, 'normal'),
    ('3  回踩期间缩量 + 波动收缩，收盘不破前高', 'k', 10.5, 'normal'),
    ('4  止损宽度 3%~5%（绝对数，硬约束）', 'k', 10.5, 'normal'),
    ('5  止损宽度 ≥ 1.2 × ATR20 且 60日箱体高<22%', 'k', 10.5, 'normal'),
    ('', 'k', 6, 'normal'),
    ('止损与出场', RED, 12, 'bold'),
    ('止损   前高水平线（不设缓冲）', 'k', 10.5, 'normal'),
    ('止盈   最高收盘回落 15% 出场', 'k', 10.5, 'normal'),
    ('      不足15%回落则持满60日收盘平', 'k', 10.5, 'normal'),
    ('仓位   每笔风险 1% 账户 ÷ 止损宽度', 'k', 10.5, 'normal'),
    ('       （止损4% → 仓位25%）', GRAY, 9.5, 'normal'),
    ('', 'k', 6, 'normal'),
    ('期望值（18年 596 笔）', GREEN, 12, 'bold'),
    ('胜率 31.9%     期望 +0.94R ≈ 每笔 +3.8%', 'k', 11, 'normal'),
    ('≥5R 占 8.2%    中位 -1R（靠右尾赚钱）', 'k', 11, 'normal'),
    ('三段样本全正：09-18 +2.40 / 19-23 +0.03 / 24-26 +0.49', 'k', 9.5, 'normal'),
    ('', 'k', 6, 'normal'),
    ('频率   约 33 笔/年（每月 2~3 个）', GRAY, 10, 'normal'),
    ('成本   双边约0.25%，扣后 +3.4%/笔', GRAY, 10, 'normal'),
]
y = .955
for s, c, fs, fw in txt:
    if s.startswith('1  ') or s.startswith('2  ') or s.startswith('3  ') or s.startswith('4  ') or s.startswith('5  '):
        axr.text(.055, y, s, fontsize=fs, color=c, va='top', transform=axr.transAxes)
    elif s.startswith(('止损 ', '止盈 ', '仓位 ', '       ', '胜率', '≥5R', '三段', '频率', '成本')):
        axr.text(.045, y, s, fontsize=fs, color=c, va='top', transform=axr.transAxes)
    else:
        axr.text(.035, y, s, fontsize=fs, color=c, va='top', transform=axr.transAxes,
                 fontweight=fw)
    y -= fs * .00205 + (.016 if s else .010)

# ---------- 底部：三种结局 ----------
sets = [('大赢 ≥3R', 0.082, 0.86), ('小赢 0~3R', 0.237, 0.22), ('止损 -1R', 0.681, 0.0)]
cols = [GREEN, BLUE, RED]
xs = np.arange(3)
bars = axb.bar(xs, [s[1] * 100 for s in sets], .5, color=cols, alpha=.85)
axb.set_xticks(xs)
axb.set_xticklabels([f'{s[0]}\n占{s[1]*100:.0f}%' for s in sets], fontsize=11)
axb.set_ylabel('出现概率 %', fontsize=11)
axb.set_ylim(0, 85)
for b, s in zip(bars, sets):
    axb.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.5,
             f'{s[1]*100:.0f}%', ha='center', fontsize=12, fontweight='bold', color=b.get_facecolor())
    # 该档平均R
    pass
axb.axhline(0, color='k', lw=.8)
axb.grid(alpha=.25, axis='y')
axb.set_title('三种结局的概率：68% 止损是常态，但 8% 的大赢单贡献了全部利润——'
              '所以仓位要小到能连亏 20 次还活着', fontsize=12, pad=8)

fig.savefig(os.path.join(FIG, 'fig24_strategy_card.png'), dpi=145, bbox_inches='tight')
plt.close(fig)
print('-> fig24_strategy_card.png')
