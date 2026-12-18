# -*- coding: utf-8 -*-
"""
d11_stats.py — 突破-回踩-压缩形态：止损宽度、R倍数、盈亏比统计与图
"""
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
OUT  = os.path.join(ROOT, '05_breakout_setup')
FIGS = os.path.join(OUT, 'figs'); os.makedirs(FIGS, exist_ok=True)

RED, GREEN, BLUE, GRAY = '#d64545', '#2e9e6b', '#3b6fd4', '#8a8a8a'

ev = pd.read_parquet(os.path.join(OUT, 'setup_events.parquet'))
H = 60
N = len(ev)

# ---- 逐事件路径模拟：止损=P，入场=T1收盘 ----
r20 = np.full(N, np.nan); r60 = np.full(N, np.nan)
r5  = np.full(N, np.nan); r10 = np.full(N, np.nan)
stop_day = np.full(N, -1)
mfe = np.full(N, np.nan); mae = np.full(N, np.nan)
r20_open = np.full(N, np.nan); r60_open = np.full(N, np.nan)   # 次日开盘入场（稳健性）
stop_day_open = np.full(N, -1)

fl = ev[[f'fl{h}' for h in range(1, H+1)]].to_numpy()
fc = ev[[f'fc{h}' for h in range(1, H+1)]].to_numpy()
fo = ev[[f'fo{h}' for h in range(1, H+1)]].to_numpy()
P  = ev['pivot'].to_numpy(); E = ev['entry'].to_numpy()
Eo = fo[:, 0].copy()

for k in range(N):
    risk = E[k] - P[k]
    if risk <= 0:
        continue
    # 收盘入场
    sd = -1
    for h in range(H):
        if np.isfinite(fl[k, h]) and fl[k, h] < P[k]:
            sd = h + 1; break
    stop_day[k] = sd
    closes = fc[k]; lows = fl[k]
    last = H - 1
    if sd > 0:
        last = min(sd - 1, H - 1)
        valid = np.isfinite(closes[:sd])
        if valid.any():
            mfe[k] = np.nanmax(np.concatenate([closes[:sd], [P[k]]])) / E[k] - 1
    if np.isfinite(lows).any():
        mae[k] = np.nanmin(lows[np.isfinite(lows)]) / E[k] - 1
    for hz, arr in ((5, r5), (10, r10), (20, r20), (60, r60)):
        d = min(hz, H) - 1
        if sd > 0 and sd <= hz:
            arr[k] = (P[k] - E[k]) / risk          # -1R
        elif np.isfinite(closes[d]):
            arr[k] = (closes[d] - E[k]) / risk
    # 次日开盘入场
    if np.isfinite(Eo[k]):
        risk2 = Eo[k] - P[k]
        if risk2 > 0:
            sd2 = -1
            for h in range(1, H):
                if np.isfinite(fl[k, h]) and fl[k, h] < P[k]:
                    sd2 = h + 1; break
            stop_day_open[k] = sd2
            for hz, arr in ((20, r20_open), (60, r60_open)):
                if sd2 > 0 and sd2 <= hz:
                    arr[k] = -1.0
                elif np.isfinite(fc[k, hz-1]):
                    arr[k] = (fc[k, hz-1] - Eo[k]) / risk2

ev['r5'], ev['r10'], ev['r20'], ev['r60'] = r5, r10, r20, r60
ev['stop_day'], ev['mfe'], ev['mae'] = stop_day, mfe, mae
ev['r20_open'], ev['r60_open'] = r20_open, r60_open
ev['year'] = ev['d1'].str[:4]

w = ev['width'] * 100
print(f'=== 事件总数 {N} ===')
print(f'止损宽度%: P10={w.quantile(.1):.2f} P25={w.quantile(.25):.2f} 中位={w.median():.2f} '
      f'P75={w.quantile(.75):.2f} P90={w.quantile(.9):.2f}')
for tag, arr in (('T1收盘入场·20日', r20), ('T1收盘入场·60日', r60),
                 ('次日开盘入场·20日', r20_open), ('次日开盘入场·60日', r60_open)):
    a = arr[np.isfinite(arr)]
    print(f'{tag}: n={len(a)} 胜率={(a>0).mean()*100:.1f}% 中位R={np.median(a):.2f} '
          f'均值R={a.mean():.2f} ≥3R占比={(a>=3).mean()*100:.1f}% ≥5R占比={(a>=5).mean()*100:.1f}% '
          f'最大R={a.max():.1f}')
sd = ev[ev['stop_day'] > 0]
print(f'触发止损占比={len(sd)/N*100:.1f}%  止损平均在第{sd["stop_day"].mean():.1f}天(自入场起)')
for tag, arr in (('20日', r20), ('60日', r60)):
    a = arr[np.isfinite(arr)]
    wins, losses = a[a > 0], a[a <= 0]
    print(f'{tag}: 平均盈利R={wins.mean():.2f} 平均亏损R={losses.mean():.2f} '
          f'盈亏比(均)={abs(wins.mean()/losses.mean()):.2f} 盈利中位R={np.median(wins):.2f}')
print(f'MAE中位={np.nanmedian(mae)*100:.2f}%  MFE中位={np.nanmedian(mfe)*100:.2f}%')
print(f'等待天数: 中位={ev["days_wait"].median()}  均值={ev["days_wait"].mean():.1f}')

# ============ 图 ============
# fig2 止损宽度分布
fig, ax = plt.subplots(figsize=(9, 5))
ax.hist(w.clip(0, 30), bins=90, color=BLUE, alpha=.75)
ax.set_xlim(0, 30)
for q, c, lab in ((.5, RED, '中位数'), (.75, '#e08b2e', 'P75'), (.9, GREEN, 'P90')):
    v = w.quantile(q)
    ax.axvline(v, color=c, ls='--', lw=1.5)
    ax.text(v + .15, ax.get_ylim()[1] * .92, f'{lab} {v:.1f}%', color=c, fontsize=11)
ax.set_xlabel('止损宽度 =（入场价−前高）/前高  %')
ax.set_ylabel('事件数')
ax.set_title(f'窄止损到底有多窄：止损宽度分布（n={N}）')
ax.grid(axis='y', color='#eee')
fig.tight_layout(); fig.savefig(os.path.join(FIGS, 'fig2_stop_width.png'), dpi=150); plt.close(fig)

# fig3 R倍数分布（60日）
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
for ax, arr, ttl in ((axes[0], r20, '持有20日'), (axes[1], r60, '持有60日')):
    a = arr[np.isfinite(arr)]
    counts, edges = np.histogram(a.clip(-1.3, 12), bins=90)
    centers = (edges[:-1] + edges[1:]) / 2
    cols = [RED if e < 0 else GREEN for e in edges[:-1]]
    ax.bar(centers, counts, width=np.diff(edges), color=cols, alpha=.85, align='center')
    ax.axvline(0, color='k', lw=1)
    ax.set_title(f'{ttl}  胜率{(a>0).mean()*100:.0f}%  中位R={np.median(a):+.2f}')
    ax.set_xlabel('R倍数（盈利/止损宽度）')
axs = axes[0]; axs.set_ylabel('事件数')
for ax in axes: ax.grid(axis='y', color='#eee')
fig.suptitle('R倍数分布：止损压在前高，赢了赚几倍R，输了只亏1R', fontsize=13)
fig.tight_layout(); fig.savefig(os.path.join(FIGS, 'fig3_r_dist.png'), dpi=150); plt.close(fig)

# fig4 按持有期曲线
hs = list(range(5, 61, 5))
med, mean, win, big = [], [], [], []
for hz in hs:
    a = []
    for k in range(N):
        if stop_day[k] > 0 and stop_day[k] <= hz: a.append(-1.0)
        elif np.isfinite(fc[k, hz-1]): a.append((fc[k, hz-1] - E[k]) / (E[k] - P[k]))
    a = np.array(a)
    med.append(np.median(a)); mean.append(a.mean())
    win.append((a > 0).mean() * 100); big.append((a >= 3).mean() * 100)
fig, ax = plt.subplots(figsize=(9.5, 5.5))
ax.plot(hs, med, 'o-', color=BLUE, label='中位R')
ax.plot(hs, mean, 's-', color=RED, label='均值R（期望）')
ax.axhline(0, color='k', lw=1)
ax.set_xlabel('持有交易日数'); ax.set_ylabel('R倍数')
ax2 = ax.twinx()
ax2.plot(hs, win, '^--', color=GREEN, alpha=.8, label='胜率%')
ax2.plot(hs, big, 'v--', color='#e08b2e', alpha=.8, label='≥3R占比%')
ax2.set_ylabel('%')
ln = ax.get_lines() + ax2.get_lines()
ax.legend(ln, [l.get_label() for l in ln], loc='center left', fontsize=10)
ax.set_title('期望随持有期变化（含止损路径）')
ax.grid(color='#eee')
fig.tight_layout(); fig.savefig(os.path.join(FIGS, 'fig4_horizon.png'), dpi=150); plt.close(fig)

# fig5 结果构成
def outcome_cat(a):
    c = np.empty(len(a), dtype=object)
    c[:] = '1-3R'
    c[a >= 3] = '3-5R'
    c[a >= 5] = '5R以上'
    c[(a > 0) & (a < 1)] = '0-1R'
    c[a <= 0] = '止损/亏损'
    return c
fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
order = ['止损/亏损', '0-1R', '1-3R', '3-5R', '5R以上']
colors = [RED, '#c9c9c9', BLUE, '#2e6fbe', GREEN]
for ax, arr, ttl in ((axes[0], r20, '20日'), (axes[1], r60, '60日')):
    a = arr[np.isfinite(arr)]
    cats = outcome_cat(a)
    vals = [(cats == o).mean() * 100 for o in order]
    ax.bar(order, vals, color=colors)
    for i, v in enumerate(vals):
        ax.text(i, v + .5, f'{v:.0f}%', ha='center', fontsize=10)
    ax.set_title(f'{ttl}退出'); ax.set_ylabel('%')
    ax.tick_params(axis='x', labelsize=9)
fig.suptitle('结果构成：亏损被止损截断在-1R，盈利端有多少跑出3R/5R', fontsize=13)
fig.tight_layout(); fig.savefig(os.path.join(FIGS, 'fig5_outcomes.png'), dpi=150); plt.close(fig)

# fig6 止损宽度分桶
bins = [0, 2, 4, 6, 8, 100]
labels = ['<2%', '2-4%', '4-6%', '6-8%', '≥8%']
ev['wbin'] = pd.cut(ev['width'] * 100, bins, labels=labels)
g = ev.dropna(subset=['r60']).groupby('wbin', observed=True)
fig, axes = plt.subplots(1, 3, figsize=(13, 4.4))
stats = pd.DataFrame({
    '胜率%': g['r60'].apply(lambda s: (s > 0).mean() * 100),
    '中位R': g['r60'].median(),
    '≥3R占比%': g['r60'].apply(lambda s: (s >= 3).mean() * 100),
    'n': g.size(),
})
for ax, col, color in zip(axes, ['胜率%', '中位R', '≥3R占比%'], [GREEN, BLUE, '#e08b2e']):
    stats[col].plot(kind='bar', ax=ax, color=color)
    ax.set_title(col); ax.tick_params(axis='x', rotation=0, labelsize=9)
    ax.grid(axis='y', color='#eee')
    for i, v in enumerate(stats[col]):
        ax.text(i, v, f'{v:.1f}', ha='center', va='bottom', fontsize=9)
fig.suptitle('止损宽度分桶 × 结果：越窄越好压吗？（60日）', fontsize=13)
fig.tight_layout(); fig.savefig(os.path.join(FIGS, 'fig6_width_buckets.png'), dpi=150); plt.close(fig)

# fig7 分年度
gy = ev.dropna(subset=['r60']).groupby('year')
fig, ax = plt.subplots(figsize=(10, 5))
yr_stats = pd.DataFrame({'中位R': gy['r60'].median(), '≥3R占比%': gy['r60'].apply(lambda s: (s >= 3).mean() * 100)})
ax.bar(yr_stats.index, gy.size(), color='#dde6f7', label='事件数')
ax.set_ylabel('事件数'); ax.tick_params(axis='x', rotation=45, labelsize=9)
ax2 = ax.twinx()
ax2.plot(yr_stats.index, yr_stats['中位R'], 'o-', color=BLUE, label='中位R')
ax2.plot(yr_stats.index, yr_stats['≥3R占比%'], 's--', color='#e08b2e', label='≥3R占比%')
ax2.set_ylabel('R / %')
ln = ax.get_lines() + ax2.get_lines()
ax.legend(ln, [l.get_label() for l in ln], fontsize=9, loc='upper left')
ax.set_title('分年度稳健性（60日退出）')
ax.grid(axis='y', color='#eee')
fig.tight_layout(); fig.savefig(os.path.join(FIGS, 'fig7_yearly.png'), dpi=150); plt.close(fig)

# fig1 形态结构示意图（合成路径）
rng = np.random.default_rng(7)
n1, n2, n3 = 30, 12, 14
seg1 = 20 + np.cumsum(rng.normal(.15, .8, n1))          # 上升趋势
seg1[-1] = seg1.max()                                    # 收盘站上前高
ph = seg1[:-5].max()                                     # 前高
seg2 = seg1[-1] + np.cumsum(rng.normal(-.5, .7, n2))     # 回踩
seg2 = np.clip(seg2, ph * 1.02, seg1[-1] + 2)
seg2[0] = seg1[-1] + .5
seg3 = seg2[-1] + np.cumsum(rng.normal(.25, .45, n3))    # 压缩后向上
hi1 = np.concatenate([seg1, seg2, seg3])
x = np.arange(len(hi1))
t0 = n1 - 1; t1 = n1 + n2 - 1
fig, ax = plt.subplots(figsize=(11, 5.5))
ax.plot(x[:n1+n2], hi1[:n1+n2], color=GRAY, lw=1.6, label='价格')
ax.plot(x[n1+n2-1:], hi1[n1+n2-1:], color=RED, lw=2.4, label='压缩后选方向')
ax.axhline(ph, color=RED, ls='--', lw=1.8)
ax.text(2, ph, '前高 = 止损线', color=RED, fontsize=12, va='bottom', ha='left')
ax.axvspan(t0, t1, color='#fff3cd', alpha=.6)
ax.annotate('T0 收盘突破前高\n（不追）', (t0, hi1[t0]), xytext=(t0 + 1, hi1[t0] + 2.2),
            fontsize=11, color='#333', arrowprops=dict(arrowstyle='->', color='#666'))
ax.annotate('回踩不破前高\n缩量+波动率压缩', ((t0 + t1) / 2, (seg2.min())),
            xytext=((t0 + t1) / 2 - 9, seg2.min() - 1.8),
            fontsize=11, color='#333', arrowprops=dict(arrowstyle='->', color='#666'))
ax.scatter([t1], [seg2[-1]], s=110, marker='^', color=RED, zorder=5)
ax.annotate('T1 压缩末端入场', (t1, seg2[-1]), xytext=(t1 + 1.5, seg2[-1] - 2),
            fontsize=11, color=RED, arrowprops=dict(arrowstyle='->', color=RED))
risk = seg2[-1] - ph
ax.annotate('', xy=(len(hi1) - 1, seg2[-1] + 4.2), xytext=(len(hi1) - 1, seg2[-1]),
            arrowprops=dict(arrowstyle='->', color=GREEN, lw=2))
ax.text(len(hi1) - 9, seg2[-1] + 3.0, '若开启新一浪\n盈利空间数倍于止损宽度',
        color=GREEN, fontsize=11, ha='right')
ax.annotate('', xy=(t1 + 4.5, seg2[-1]), xytext=(t1 + 4.5, ph),
            arrowprops=dict(arrowstyle='->', color=RED, lw=2))
ax.text(t1 + 5, ph - 1.2, '止损宽度极窄', color=RED, fontsize=11, va='top')
ax.set_title('研究对象：突破→回踩→缩量压缩→窄止损介入（示意）')
ax.legend(loc='upper left', fontsize=10)
ax.grid(color='#eee')
ax.set_xlabel('交易日'); ax.set_ylabel('价格（示意）')
fig.tight_layout(); fig.savefig(os.path.join(FIGS, 'fig1_schematic.png'), dpi=150); plt.close(fig)

ev.to_parquet(os.path.join(OUT, 'setup_events_scored.parquet'))
stats.to_csv(os.path.join(OUT, 'width_bucket_stats.csv'), encoding='utf-8-sig')
print('\n图已输出到', FIGS)
