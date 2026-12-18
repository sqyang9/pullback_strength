# -*- coding: utf-8 -*-
"""d21_sensitivity.py — 宽度/ATR 比值的敏感性 + 最终方案图"""
import os, sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.stdout.reconfigure(encoding='utf-8', errors='replace')
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei']
plt.rcParams['axes.unicode_minus'] = False

ROOT = r'E:\00_programing\A股数据\research\pullback_strength'
OUT = os.path.join(ROOT, '05_breakout_setup')
FIGS = os.path.join(OUT, 'figs')
RED, GREEN, BLUE, ORANGE, GRAY, PURPLE = '#d64545', '#2e9e6b', '#3b6fd4', '#e08a2e', '#8a8a8a', '#8b5cc7'

f = pd.read_parquet(os.path.join(ROOT, '02_build', 'features.parquet'))
f = f[f['r20'].notna()].copy()
f['year'] = pd.to_numeric(f['year'], errors='coerce'); f = f[f['year'].notna()]
f['year'] = f['year'].astype(int)
lo = f[(f['width'] >= .03) & (f['width'] < .05)].copy()
lo['ar'] = lo['width'] / lo['atr_pct']


def _sim_exit(evd, mask, target=5.0, hold=40, H=60):
    """跳空感知出场：止损=前高，收盘触及 target*R 止盈，或 hold 日到期"""
    N = len(evd)
    fl = evd[[f'fl{h}' for h in range(1, H + 1)]].to_numpy(np.float64)
    fc = evd[[f'fc{h}' for h in range(1, H + 1)]].to_numpy(np.float64)
    fo = evd[[f'fo{h}' for h in range(1, H + 1)]].to_numpy(np.float64)
    E = evd['entry'].to_numpy(np.float64); P = evd['pivot'].to_numpy(np.float64)
    out = np.full(N, np.nan)
    for k in np.flatnonzero(mask):
        rk = E[k] - P[k]
        if not np.isfinite(rk) or rk <= 0:
            continue
        done = False
        for h in range(min(hold, H)):
            c = fc[k, h]; lo = fl[k, h]
            if not np.isfinite(c):
                break
            if np.isfinite(lo) and lo < P[k]:
                px = fo[k, h]
                px = px if (np.isfinite(px) and px < P[k]) else P[k]
                out[k] = (px - E[k]) / rk; done = True; break
            if c >= E[k] + target * rk:
                out[k] = (c - E[k]) / rk; done = True; break
        if not done:
            h = min(hold, H) - 1; v = fc[k, h]
            while not np.isfinite(v) and h > 0:
                h -= 1; v = fc[k, h]
            if np.isfinite(v):
                out[k] = (v - E[k]) / rk
    return out


fig, axes = plt.subplots(1, 3, figsize=(19.5, 5.7))

# (a) 阈值梯度
ax = axes[0]
ths = np.arange(0.5, 1.75, 0.05)
Rs, Wr = [], []
for th in ths:
    a = lo.loc[lo['ar'] >= th, 'r20']
    Rs.append(a.mean()); Wr.append((a > 0).mean() * 100)
ax.plot(ths, Rs, 'o-', color=BLUE, ms=4, lw=1.8, label='期望 R（左轴）')
ax.axhline(lo['r20'].mean(), color=GRAY, ls='--', lw=1.2)
ax.text(0.52, lo['r20'].mean() + .012, '基准 0.24R', fontsize=9, color=GRAY)
ax2 = ax.twinx()
ax2.plot(ths, Wr, 's--', color=ORANGE, ms=3.5, lw=1.4, label='胜率 %（右轴）')
ax2.set_ylabel('胜率 %', color=ORANGE)
ax.axvspan(1.1, 1.4, color=GREEN, alpha=.13)
ax.text(1.25, min(Rs) * .98, '推荐区间\n1.1-1.4', ha='center', fontsize=9.5, color=GREEN, fontweight='bold')
ax.set_xlabel('止损宽度 ÷ ATR20  阈值'); ax.set_ylabel('期望 R', color=BLUE)
ax.set_title('(a) 阈值梯度是平滑的，不是过拟合尖峰', fontsize=12.5, fontweight='bold')
ax.legend(loc='upper right', fontsize=9); ax2.legend(loc='lower right', fontsize=9); ax.grid(alpha=.3)

# (b) 按个股 ATR% 分档
ax = axes[1]
q = pd.qcut(lo['atr_pct'], 5)
g = lo.groupby(q, observed=True)['r20'].agg(['size', 'mean', lambda s: (s > 0).mean() * 100])
g.columns = ['n', 'R', 'win']
g = g.reset_index()
x = np.arange(len(g))
ax.bar(x - .2, g['R'], .4, color=BLUE, label='期望 R')
ax.bar(x + .2, g['win'] / 8, .4, color=RED, alpha=.7, label='胜率 % ÷8')
for i, r in g.iterrows():
    ax.text(i - .2, r['R'] + .01, f"{r['R']:.2f}", ha='center', fontsize=9)
    ax.text(i + .2, r['win'] / 8 + .01, f"{r['win']:.0f}%", ha='center', fontsize=9, color=RED)
labs = [f"{i.left*100:.1f}-{i.right*100:.1f}%" for i in g['atr_pct']]
ax.set_xticks(x); ax.set_xticklabels(labs, fontsize=8.5)
ax.set_xlabel('个股 ATR20%（日波动率）'); ax.set_ylabel('期望 R / 胜率(÷8)')
ax.legend(fontsize=9); ax.grid(axis='y', alpha=.3)
ax.set_title('(b) 波动越低的股票，同样的3-5%止损越安全', fontsize=12.5, fontweight='bold')

# (c) 最终方案对比
ax = axes[2]
plans = [('基准：3-5%止损\n20日', np.ones(len(lo), bool)),
         ('+止损≥1.2×ATR\n20日', lo['ar'] >= 1.2),
         ('+≥1.2ATR +箱体<22%\n20日', (lo['ar'] >= 1.2) & (lo['box_h60'] < .22)),
         ('+≥1.2ATR +箱体<22%\n5R止盈·40日', None)]
vals = []; ns = []; segs = []
# 第四个方案需要出场模拟（5R止盈/40日）
evp = pd.read_parquet(os.path.join(ROOT, '05_breakout_setup', 'setup_events_scored.parquet'))
evp = evp[(evp['width'] >= .03) & (evp['width'] < .05)].reset_index(drop=True)
evp = evp.merge(f[['sym', 'd1', 'box_h60', 'year', 'r20', 'atr_pct']], on=['sym', 'd1'], how='left', suffixes=('', '_f'))
evp['ar'] = evp['width'] / evp['atr_pct']
m4 = (evp['ar'] >= 1.2) & (evp['box_h60'] < .22)
r4 = _sim_exit(evp, m4)   # 5R止盈·40日
for name, m, rr in [(plans[0][0], plans[0][1], None), (plans[1][0], plans[1][1], None),
                    (plans[2][0], plans[2][1], None), (plans[3][0], None, r4)]:
    if rr is None:
        d = lo.loc[m]
        vals.append(d['r20'].mean()); ns.append(len(d))
        segs.append([d.loc[d['year'] <= 2018, 'r20'].mean(),
                     d.loc[d['year'].between(2019, 2023), 'r20'].mean(),
                     d.loc[d['year'] >= 2024, 'r20'].mean()])
    else:
        a = rr[np.isfinite(rr)]
        vals.append(a.mean()); ns.append(len(a))
        segs.append([np.nanmean(rr[m4 & (evp['year_f'] <= 2018)]),
                     np.nanmean(rr[m4 & evp['year_f'].between(2019, 2023)]),
                     np.nanmean(rr[m4 & (evp['year_f'] >= 2024)])])
x = np.arange(len(plans))
bars = ax.bar(x, vals, .55, color=[GRAY, GREEN, BLUE, PURPLE])
for i, (v, n_, sg) in enumerate(zip(vals, ns, segs)):
    ax.text(i, v + .02, f'{v:.2f}R', ha='center', fontsize=10.5)
    ax.text(i, v + .075, f'n={n_}', ha='center', fontsize=8.5, color=GRAY)
    mark = '● 三段全正' if min(sg) > 0 else '○ 有负段'
    ax.text(i, -.06, mark, ha='center', fontsize=9,
            color=GREEN if min(sg) > 0 else RED)
ax.set_xticks(x); ax.set_xticklabels([p[0] for p in plans], fontsize=8.5)
ax.set_ylabel('期望 R'); ax.set_ylim(-0.09, max(vals) * 1.28); ax.grid(axis='y', alpha=.3)
ax.set_title('(c) 推荐组合（基于20日口径）', fontsize=12.5, fontweight='bold')
fig.suptitle('“窄止损”必须相对个股波动定义：3-5%对低波动股是安全线，对高波动股是噪音线',
             fontsize=14.5, fontweight='bold', y=1.02)
fig.tight_layout(); fig.savefig(os.path.join(FIGS, 'fig20_sensitivity.png'), dpi=140, bbox_inches='tight')
plt.close(fig)
print('-> figs/fig20_sensitivity.png')
for i, (name, sg) in enumerate(zip([p[0].replace(chr(10), ' ') for p in plans], segs)):
    print(f'{name:32s} n={ns[i]:5d} R={vals[i]:.3f}  三段: {[round(s,3) for s in sg]}')
