# -*- coding: utf-8 -*-
"""d25_halfyear_chain.py — 最佳策略在随机半年内的信号接续表达
上半：大盘背景 + 每笔持仓区间甘特条（红=赚 绿=亏）
下半：按出场顺序的累计 R 阶梯曲线（真实账户路径）
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import matplotlib.dates as mdates

plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei']
plt.rcParams['axes.unicode_minus'] = False

ROOT = r'E:\00_programing\A股数据\research\pullback_strength'
OUT = os.path.join(ROOT, '05_breakout_setup')
FIG = os.path.join(OUT, 'figs')
DATA = os.path.join(ROOT, '01_data', 'stock_hfq')
H = 60
RED, GREEN, BLUE, ORANGE, GRAY, PURPLE = '#d64545', '#2e9e6b', '#3b6fd4', '#e08a2e', '#8a8a8a', '#8a5cc4'

HALF = '2022H2'
Y0, M0, Y1, M1 = 2022, 7, 2023, 1

ev = pd.read_parquet(os.path.join(OUT, 'setup_events_scored.parquet')).reset_index(drop=True)
fe = pd.read_parquet(os.path.join(ROOT, '02_build', 'features.parquet'))[['sym', 'd1', 'atr_pct', 'box_h60']]
ev = ev.merge(fe, on=['sym', 'd1'], how='left')
ev['sym_full'] = ev['sym'].str.zfill(6)

W = ev['width'].to_numpy(float); ATR = ev['atr_pct'].to_numpy(float); BOX = ev['box_h60'].to_numpy(float)
mask = (W >= .03) & (W < .05) & (ATR * 1.2 <= W) & (BOX < .22)
g = ev[mask].copy()
g['dt'] = pd.to_datetime(g['d1'])
g = g[(g['dt'] >= '2022-07-01') & (g['dt'] < '2023-01-01')].sort_values('dt').reset_index(drop=True)
print('2022H2 信号数:', len(g))


def simulate(row):
    fl = row[[f'fl{h}' for h in range(1, H + 1)]].to_numpy(float)
    fc = row[[f'fc{h}' for h in range(1, H + 1)]].to_numpy(float)
    fo = row[[f'fo{h}' for h in range(1, H + 1)]].to_numpy(float)
    e, p = float(row['entry']), float(row['pivot'])
    rs = e - p
    stop, hw = p, e
    for h in range(H):
        cl = fc[h]
        if not np.isfinite(cl):
            break
        lo = fl[h]
        if np.isfinite(lo) and lo < stop:
            op = fo[h]
            px = op if (np.isfinite(op) and op < stop) else stop
            return (px - e) / rs, h + 1, px, 'trend' if False else 'trail'
        hw = max(hw, cl)
        stop = max(stop, hw * .85)
    j = H - 1
    while j >= 0 and not np.isfinite(fc[j]):
        j -= 1
    return (fc[j] - e) / rs, j + 1, fc[j], 'time'


# 计算每笔的出场日
recs = []
for _, row in g.iterrows():
    mkt = 'SH' if row['sym_full'][0] in '69' else 'SZ'
    df = pd.read_parquet(os.path.join(DATA, mkt, f"{row['sym_full']}.parquet"))
    df['d'] = df['date'].astype(str)
    i1 = df.index[df['d'] == row['d1']][0]
    R, hold, px, typ = simulate(row)
    ie = min(i1 + hold, len(df) - 1)
    recs.append({'sym': row['sym_full'], 'din': row['dt'], 'dout': pd.to_datetime(df.loc[ie, 'd']),
                 'R': R, 'hold': hold, 'width': row['width'] * 100, 'typ': typ,
                 'entry': row['entry'], 'exit': px})
T = pd.DataFrame(recs)
T['ret%'] = T['R'] * T['width']
print(T[['sym', 'din', 'dout', 'R', 'hold', 'width']].round(2).to_string(index=False))
print('\n总R=%.2f 胜率=%.0f%% 平均R=%.2f' % (T['R'].sum(), (T['R'] > 0).mean() * 100, T['R'].mean()))

# 累计（按出场排序）
Ts = T.sort_values('dout').reset_index(drop=True)
Ts['cum'] = Ts['R'].cumsum()
mdd = (Ts['cum'] - Ts['cum'].cummax()).min()

# 大盘
bm = pd.read_parquet(os.path.join(ROOT, '01_data', 'benchmark.parquet'))
bm['dt'] = pd.to_datetime(bm['date'].astype(str))
idx = bm[(bm['bench'] == 'hs300') & (bm['dt'] >= '2022-06-25') & (bm['dt'] <= '2022-12-31')].sort_values('dt').reset_index(drop=True)
idx['norm'] = idx['close'] / idx['close'].iloc[0] * 100

fig = plt.figure(figsize=(16, 11))
gs = fig.add_gridspec(3, 1, height_ratios=[1.1, 3.0, 1.9], hspace=.13)

# ---------- (a) 大盘 ----------
ax0 = fig.add_subplot(gs[0])
ax0.plot(idx['dt'], idx['norm'], color=GRAY, lw=1.8)
ax0.axhline(100, color='#bbb', ls=':', lw=1)
ax0.fill_between(idx['dt'], 100, idx['norm'],
                 where=idx['norm'] >= 100, color=RED, alpha=.13)
ax0.fill_between(idx['dt'], 100, idx['norm'],
                 where=idx['norm'] < 100, color=GREEN, alpha=.13)
chg = idx['norm'].iloc[-1] - 100
ax0.text(idx['dt'].iloc[2], idx['norm'].max() * .995,
         f'同期沪深300 {chg:+.1f}%（2022H2 是熊市半年）', fontsize=11, va='top', color='#444')
ax0.set_ylabel('大盘指数\n(区间首日=100)', fontsize=9)
ax0.set_title('随机半年样本：2022 年下半年（7-12月）· 最佳策略信号接续全景', fontsize=14, pad=8)
ax0.grid(alpha=.2)
ax0.tick_params(labelbottom=False, labelsize=8)

# ---------- (b) 甘特 ----------
ax1 = fig.add_subplot(gs[1])
n = len(T)
for i, r in T.iterrows():
    y = n - 1 - i
    col = RED if r['R'] > 0 else GREEN
    ax1.plot([r['din'], r['dout']], [y, y], color=col, lw=7, solid_capstyle='round', alpha=.85, zorder=3)
    ax1.scatter([r['din']], [y], marker='>', s=55, color='#333', zorder=5)
    ax1.scatter([r['dout']], [y], marker='X', s=80, color='black', zorder=5)
    ax1.text(r['dout'] + pd.Timedelta(days=4), y,
             f"{r['R']:+.1f}R  ({r['ret%']:+.1f}%)", fontsize=9.2, va='center', color=col, fontweight='bold')
    ax1.text(pd.Timestamp('2022-05-26'), y, f"{r['sym']}  止损{r['width']:.1f}%",
             fontsize=9.2, ha='right', va='center', color='#333')
    # 持仓天数
    ax1.text(r['din'] + (r['dout'] - r['din']) / 2, y + .34, f"{r['hold']}日",
             fontsize=7.5, ha='center', va='center', color=col, alpha=.9)
ax1.set_ylim(-1, n)
ax1.set_yticks([])
ax1.set_xlim(pd.Timestamp('2022-05-22'), pd.Timestamp('2023-04-12'))
ax1.grid(axis='x', alpha=.22)
ax1.text(.005, .99, '9笔信号，按入场时间由上到下', transform=ax1.transAxes,
         fontsize=9, va='top', ha='left', color='#666')
ax1.tick_params(labelbottom=False, labelsize=8)
ax1.legend(handles=[plt.Line2D([], [], color=RED, lw=6, label='盈利单'),
                    plt.Line2D([], [], color=GREEN, lw=6, label='止损单')],
           loc='lower left', fontsize=9, ncol=2)

# ---------- (c) 累计R ----------
ax2 = fig.add_subplot(gs[2], sharex=ax1)
xs = [Ts['dout'].iloc[0]] + list(Ts['dout'])
ys = [0] + list(Ts['cum'])
ax2.step(xs, ys, where='post', color=PURPLE, lw=2.4, zorder=4)
ax2.axhline(0, color='k', lw=1)
ax2.fill_between(xs, 0, ys, step='post', color=PURPLE, alpha=.13)
for i, r in Ts.iterrows():
    ax2.scatter([r['dout']], [r['cum']], s=45, color=RED if r['R'] > 0 else GREEN,
                zorder=6, edgecolor='white', lw=1)
    ax2.text(r['dout'], r['cum'] + (0.28 if r['R'] > 0 else -0.38),
             f"{r['cum']:+.1f}", fontsize=8.5, ha='center',
             color=RED if r['R'] > 0 else GREEN)
ax2.set_xlim(pd.Timestamp('2022-05-22'), pd.Timestamp('2023-04-12'))
for ax in (ax1, ax2):
    ax.axvline(pd.Timestamp('2022-12-31'), color=GRAY, ls=':', lw=1.2, zorder=2)
ax1.text(pd.Timestamp('2022-12-31'), n - .45, ' 半年末', fontsize=8.5, color=GRAY, va='top')
ax2.set_ylabel('累计 R', fontsize=10)
ax2.set_xlabel('日期', fontsize=10)
ax2.grid(alpha=.22)
ax2.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
ax2.xaxis.set_major_locator(mdates.MonthLocator())
ax2.tick_params(labelsize=8)
ax2.set_title(f'按出场顺序的真实账户路径：9 笔累计 {T["R"].sum():+.1f}R，'
              f'胜率 {(T["R"]>0).mean()*100:.0f}%，最大回撤 {mdd:.1f}R '
              f'（每笔风险1%账户 → 半年账户 {T["R"].sum()*1:+.1f}%）',
              fontsize=11.5, pad=6)

fig.savefig(os.path.join(FIG, 'fig25_halfyear_chain.png'), dpi=145, bbox_inches='tight')
plt.close(fig)

# 明细表
T['cum'] = T['R'].cumsum()
T.to_csv(os.path.join(OUT, 'halfyear_2022H2_trades.csv'), index=False, encoding='utf-8-sig')
print('\n-> fig25_halfyear_chain.png')
print('最大连亏:')
s = 0; mx = 0
for r in T['R']:
    s = s + 1 if r <= 0 else 0
    mx = max(mx, s)
print(mx, '笔')
