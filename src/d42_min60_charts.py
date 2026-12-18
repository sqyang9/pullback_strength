# -*- coding: utf-8 -*-
"""d42_min60_charts.py — fig37/fig38：60min 换级别检验的可视化"""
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
FIGS = os.path.join(OUT, 'figs')
HR = r'E:\00_programing\A股数据\kdata\parquet\hour\none'
DN = r'E:\00_programing\A股数据\kdata\parquet\day\none'
HQ = os.path.join(ROOT, '01_data', 'stock_hfq')
BLUE, RED, ORANGE, PURPLE, GRAY = '#1a5fb4', '#c01c28', '#e08b2e', '#813d9c', '#777'


def load_hour_adj(sym):
    mk = 'SH' if str(sym).startswith(('6', '9')) else 'SZ'
    fp = os.path.join(HR, mk, f'{sym}.parquet')
    if not os.path.exists(fp):
        return None
    h = pd.read_parquet(fp)[['datetime', 'open', 'high', 'low', 'close', 'volume']].copy()
    h['dt'] = h['datetime'].astype(str).str[:10]
    dn = pd.read_parquet(os.path.join(DN, mk, f'{sym}.parquet'))[['datetime', 'close']]
    dn['dt'] = dn['datetime'].astype(str).str[:10]
    q = pd.read_parquet(os.path.join(HQ, mk, f'{sym}.parquet'))[['date', 'close']]
    q['dt'] = q['date'].astype(str).str[:10]
    f = dn.merge(q, on='dt', suffixes=('_r', '_q'))
    f['fac'] = f['close_q'] / f['close_r']
    h = h.merge(f[['dt', 'fac']], on='dt', how='left')
    h['fac'] = h['fac'].ffill().bfill()
    for c in ['open', 'high', 'low', 'close']:
        h[c] = h[c].astype(float) * h['fac'].astype(float)
    h = h.sort_values('datetime').reset_index(drop=True)
    h['ma5d'] = h['close'].shift(1).rolling(20).mean()     # 5 日线
    h['ma20d'] = h['close'].shift(1).rolling(80).mean()    # 20 日线
    return h


def kbar(ax, x, o, h, l, c, w=.6, upc='#c01c28', dnc='#1a9e5c'):
    for xi, oi, hi, li, ci in zip(x, o, h, l, c):
        col = upc if ci >= oi else dnc
        ax.plot([xi, xi], [li, hi], color=col, lw=.7, zorder=2)
        ax.add_patch(Rectangle((xi - w / 2, min(oi, ci)), w, max(abs(ci - oi), 1e-6),
                               facecolor=col if ci >= oi else col, edgecolor=col,
                               lw=.4, alpha=.85 if ci >= oi else .85, zorder=3))


# ================= fig38：688219 双级别对照 =================
SYM, D1 = '688219', '2023-02-15'
ev = pd.read_parquet(os.path.join(OUT, 'setup_events_scored.parquet'))
r = ev[(ev['sym'].astype(str) == SYM) & (ev['d1'].astype(str).str[:10] == D1)].iloc[0]
PIV, ENTRY = float(r['pivot']), float(r['entry'])

d = pd.read_parquet(os.path.join(HQ, 'SH', f'{SYM}.parquet'))
d['dt'] = d['date'].astype(str).str[:10]
d = d.sort_values('dt').reset_index(drop=True)
i1 = d.index[d['dt'] <= D1][-1]
seg = d.loc[i1 - 55:i1 + 25].reset_index(drop=True)
pos1 = int((d['dt'] <= D1).sum()) - 1
ma20 = d['close'].rolling(20).mean().iloc[pos1]
ma10 = d['close'].rolling(10).mean().iloc[pos1]

h = load_hour_adj(SYM)
h = h[(h['dt'] >= seg['dt'].iloc[0]) & (h['dt'] <= seg['dt'].iloc[-1])].reset_index(drop=True)
imask = h['datetime'].astype(str) <= f'{D1} 15:00:00'
ih = int(imask.sum()) - 1
ma5h = h['ma5d'].iloc[ih]
ma20h = h['ma20d'].iloc[ih]

fig, axes = plt.subplots(2, 1, figsize=(15, 10.5), gridspec_kw={'height_ratios': [1, 1]})

# --- 上：日线 ---
ax = axes[0]
x = np.arange(len(seg))
kbar(ax, x, seg['open'].to_numpy(float), seg['high'].to_numpy(float),
     seg['low'].to_numpy(float), seg['close'].to_numpy(float))
dma20 = d['close'].rolling(20).mean().loc[i1 - 55:i1 + 25].to_numpy()
ax.plot(x, dma20, color=ORANGE, lw=1.6, label='MA20（日线）')
ax.axhline(PIV, color=RED, ls='--', lw=1.5, label=f'前高/止损 {PIV:.2f}')
i_entry = int((seg['dt'] <= D1).sum()) - 1
ax.scatter([i_entry], [ENTRY], marker='^', s=180, color=BLUE, zorder=6, label=f'入场 {ENTRY:.2f}')
ax.annotate(f'止损位 {PIV:.2f}\nMA20    {ma20:.2f}\n两者仅差 {(PIV / ma20 - 1) * 100:+.1f}%',
            xy=(i_entry + 6, PIV), xytext=(i_entry + 10, PIV * 1.055),
            fontsize=10, color=RED, bbox=dict(fc='white', ec=RED, alpha=.9, lw=1),
            arrowprops=dict(arrowstyle='->', color=RED, lw=1.2))
ax.set_title(f'{SYM} 日线：T1 入场上悬 {((ENTRY / ma20 - 1) * 100):.1f}%，止损位与 MA20 几乎重合', fontsize=12)
ax.set_ylabel('价格（后复权）')
ax.legend(loc='upper left', fontsize=9)
ax.grid(alpha=.25)

# --- 下：60 分钟 ---
ax = axes[1]
xh = np.arange(len(h))
kbar(ax, xh, h['open'].to_numpy(float), h['high'].to_numpy(float),
     h['low'].to_numpy(float), h['close'].to_numpy(float), w=.55)
ax.plot(xh, h['ma5d'], color=PURPLE, lw=1.5, label='MA20H（60min，≈5日线）')
ax.plot(xh, h['ma20d'], color=ORANGE, lw=1.3, ls='-.', label='MA80H（60min，≈20日线）')
ax.axhline(PIV, color=RED, ls='--', lw=1.5, label=f'前高/止损 {PIV:.2f}')
ax.scatter([ih], [ENTRY], marker='^', s=160, color=BLUE, zorder=6, label='T1 收盘入场')
# 首个跌破 MA20H 的小时
after = h[(h['dt'] > D1)].head(12)
br = after[after['close'] < after['ma5d']]
if len(br):
    jb = br.index[0]
    ax.scatter([jb], [br['close'].iloc[0]], marker='x', s=140, color='black', zorder=7,
               label=f'小时收盘破 MA20H（{br["datetime"].iloc[0]}）')
ax.annotate(f'MA20H {ma5h:.2f}（在入场价下方 {(1 - ma5h / ENTRY) * 100:.1f}%）\n'
            f'MA80H {ma20h:.2f}（≈日线 MA20 {ma20:.2f}）',
            xy=(ih, ma5h), xytext=(ih - 95, ma5h * 1.045),
            fontsize=10, color=PURPLE, bbox=dict(fc='white', ec=PURPLE, alpha=.92, lw=1),
            arrowprops=dict(arrowstyle='->', color=PURPLE, lw=1.2))
ax.set_title('同一段行情在 60min 上的样子：价格一直贴着 5 日线走，"回踩均线"是常态而非信号',
             fontsize=12)
ax.set_ylabel('价格（后复权）')
ax.legend(loc='upper left', fontsize=9, ncol=2)
ax.grid(alpha=.25)

fig.suptitle('fig38 为什么换级别改不了结果：止损位（前高）与 MA20 在日线上就是同一个位置', fontsize=13.5)
fig.tight_layout()
fig.savefig(os.path.join(FIGS, 'fig38_min60_case.png'), dpi=130)
print('saved fig38')

# ================= fig37：三面板汇总 =================
fig, axes = plt.subplots(1, 3, figsize=(17.5, 5.6))

# A 覆盖对比
ax = axes[0]
labs = ['日线 MA20', '60min MA20H\n(≈5日线)', '60min MA40H\n(≈10日线)', '60min MA80H\n(≈20日线)']
vals = [84, 88, 87, 73]
cols_a = [GRAY, BLUE, '#2f7ec4', '#6ba3d6']
ax.bar(range(4), vals, color=cols_a, width=.58)
for i, v in enumerate(vals):
    ax.text(i, v + 1.8, f'{v}%', ha='center', fontsize=12, fontweight='bold', color=cols_a[i])
ax.set_xticks(range(4))
ax.set_xticklabels(labs, fontsize=9)
ax.set_ylim(0, 105)
ax.set_ylabel('T1 后 10 个交易日内回踩到该均线的比例')
ax.annotate('只多 4 个百分点', xy=(0.5, 92), xytext=(1.4, 100), fontsize=10, color=RED,
            arrowprops=dict(arrowstyle='->', color=RED, lw=1.3))
ax.set_title('A. 换级别确实"看得到回踩"，但只多 4 个点\n日线 MA20 也有 84% 会碰到', fontsize=11.5)
ax.grid(axis='y', alpha=.3)

# B 分组的真实答案
ax = axes[1]
groups = ['日线不触 MA20\n（突破太猛的强势股）', '日线触 MA20\n（回踩充分的普通票）']
x = np.arange(2)
b_base = [2.56, -0.24]
b_60 = [2.80, -0.19]
ax.bar(x - .19, b_base, .36, color=GRAY, label='T1 收盘入场（基线）')
ax.bar(x + .19, b_60, .36, color=BLUE, label='60min 等回踩 MA20H 入场')
for i in range(2):
    ax.text(i - .19, b_base[i] + (.08 if b_base[i] > 0 else -.22), f'{b_base[i]:+.2f}',
            ha='center', fontsize=11, fontweight='bold', color='#333')
    ax.text(i + .19, b_60[i] + (.08 if b_60[i] > 0 else -.22), f'{b_60[i]:+.2f}',
            ha='center', fontsize=11, fontweight='bold', color=BLUE)
ax.axhline(0, color='black', lw=.8)
ax.set_xticks(x); ax.set_xticklabels(groups, fontsize=9.5)
ax.set_ylabel('期望 R')
ax.set_ylim(-.9, 3.3)
ax.annotate('n=45，含 15 笔大赢', xy=(0, 2.56), xytext=(-.42, 3.02), fontsize=9, color='#333')
ax.annotate('n=230，含 14 笔大赢', xy=(1, -.24), xytext=(.6, -.78), fontsize=9, color='#333')
ax.set_title('B. 真正的答案：回踩本身是弱势信号\n不回踩的 45 笔 +2.56R，回踩的 230 笔 −0.24R', fontsize=11.5)
ax.legend(fontsize=9, loc='upper right')
ax.grid(axis='y', alpha=.3)

# C R 一致性散点
ax = axes[2]
D = pd.read_parquet(os.path.join(OUT, 'min60_detail_ma20.parquet'))
t = D[D['found'] == 1].dropna(subset=['R2'])
ax.scatter(np.clip(t['R0'], -1.2, 8), np.clip(t['R2'], -1.2, 8), s=18, alpha=.55, color=BLUE)
lim = [-1.3, 8.2]
ax.plot(lim, lim, color=RED, ls='--', lw=1.2, label='y = x（结果完全相同）')
ax.set_xlim(lim); ax.set_ylim(lim)
ax.set_xlabel('T1 收盘入场 的 R')
ax.set_ylabel('60min 等回踩 MA20H 入场 的 R')
r_corr = np.corrcoef(t['R0'], t['R2'])[0, 1]
same = (abs(t['R2'] - t['R0']) < 1e-9).mean() * 100
ax.set_title(f'C. 为什么没用：入场价几乎没变\n相关 {r_corr:.3f}，{same:.0f}% 完全一致（vs T1 收盘 中位 −0.13%）',
             fontsize=11.5)
ax.legend(fontsize=9, loc='upper left')
ax.grid(alpha=.3)

fig.suptitle('fig37 60 分钟级别入场检验：能接住"日线够不到"的强势股，但不创造额外收益', fontsize=13.5)
fig.tight_layout()
fig.savefig(os.path.join(FIGS, 'fig37_min60.png'), dpi=130)
print('saved fig37')
