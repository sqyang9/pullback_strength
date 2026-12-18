# -*- coding: utf-8 -*-
"""
动态止盈（移动止损）研究：
  入场=E(T1收盘)，初始止损=前高P，之后按"从持仓期最高收盘回撤 x%"上移止损。
  每日顺序严格因果：先用【昨日收盘后计算出的 stop】判断今日最低价是否触发，再用今日收盘更新水位。

三个关键问题：
  Q1 回撤容忍度 x% 至少要多大，整体期望 R 才 > 0？
  Q2 保本所需的"单笔最低止盈幅度"是多少（按胜率换算的 breakeven 平均盈利）？
  Q3 太紧的 trailing 砍掉了什么（右尾被腰斩的量化）

输出：05_breakout_setup/trailing_grid.csv, breakeven.csv, figs/fig21~23
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager

ROOT = r'E:\00_programing\A股数据\research\pullback_strength'
OUT = os.path.join(ROOT, '05_breakout_setup')
FIG = os.path.join(OUT, 'figs')
os.makedirs(FIG, exist_ok=True)
H = 60

for fp in [r'C:\Windows\Fonts\msyh.ttc', r'C:\Windows\Fonts\simhei.ttf']:
    if os.path.exists(fp):
        font_manager.fontManager.addfont(fp)
        plt.rcParams['font.sans-serif'] = [font_manager.FontProperties(fname=fp).get_name()]
        break
plt.rcParams['axes.unicode_minus'] = False

RED, GREEN, BLUE, ORANGE, GRAY, PURPLE = '#d64545', '#2e9e6b', '#3b6fd4', '#e08a2e', '#8a8a8a', '#8a5cc4'

# ---------- 数据 ----------
ev = pd.read_parquet(os.path.join(OUT, 'setup_events_scored.parquet')).reset_index(drop=True)
fe = pd.read_parquet(os.path.join(ROOT, '02_build', 'features.parquet'))[
    ['sym', 'd1', 'atr_pct', 'box_h60', 'macd_hist']]
ev = ev.merge(fe, on=['sym', 'd1'], how='left')

E = ev['entry'].to_numpy(float)
P = ev['pivot'].to_numpy(float)
W = ev['width'].to_numpy(float)
YR = pd.to_numeric(ev['year'], errors='coerce').to_numpy()
ATRP = ev['atr_pct'].to_numpy(float)
N = len(ev)

FL = ev[[f'fl{h}' for h in range(1, H + 1)]].to_numpy(float).tolist()
FC = ev[[f'fc{h}' for h in range(1, H + 1)]].to_numpy(float).tolist()
FO = ev[[f'fo{h}' for h in range(1, H + 1)]].to_numpy(float).tolist()
Ea, Pa = E.tolist(), P.tolist()
print(f'事件数={N}  3-5%子集={int(((W>=.03)&(W<.05)).sum())}')


def run(k, trail, arm, hold=H):
    """trail: 从最高收盘回撤比例; arm: 浮盈达到 arm 倍R 后才启动移动止损(0=立即)"""
    e = Ea[k]; p = Pa[k]; rs = e - p
    if not (rs > 0):
        return np.nan, 0, 'bad'
    fl, fc, fo = FL[k], FC[k], FO[k]
    stop = p
    hw = e
    armed = arm <= 0
    for h in range(hold):
        cl = fc[h]
        if cl != cl:
            break
        lo = fl[h]
        # 1) 用昨日 stop 判断今日是否触发
        if lo == lo and lo < stop:
            op = fo[h]
            px = op if (op == op and op < stop) else stop
            return (px - e) / rs, h + 1, 'trail'
        # 2) 今日收盘更新水位与 stop（明日生效）
        if cl > hw:
            hw = cl
        if not armed and (hw - e) / rs >= arm:
            armed = True
            if stop < e:
                stop = e
        if armed:
            c = hw * (1 - trail)
            if c > stop:
                stop = c
    j = hold - 1
    while j >= 0 and (fc[j] != fc[j]):
        j -= 1
    if j < 0:
        return np.nan, 0, 'bad'
    return (fc[j] - e) / rs, j + 1, 'time'


def batch(mask, trails, arms, hold=H, label=''):
    rows = []
    idx = np.flatnonzero(mask)
    for arm in arms:
        for t in trails:
            R = np.full(len(idx), np.nan)
            D = np.zeros(len(idx), int)
            T = np.empty(len(idx), object)
            for i, k in enumerate(idx):
                R[i], D[i], T[i] = run(k, t, arm, hold)
            ok = np.isfinite(R)
            a = R[ok]; dd = D[ok]; tt = T[ok]
            y = YR[idx][ok]
            trail_exit = tt == 'trail'
            rows.append({
                '子集': label, '启动': '立即' if arm <= 0 else f'{arm:g}R后', '回撤容忍%': round(t * 100, 1),
                'n': int(ok.sum()), '胜率%': (a > 0).mean() * 100, '期望R': a.mean(),
                '中位R': np.median(a), '≥3R%': (a >= 3).mean() * 100, '≥5R%': (a >= 5).mean() * 100,
                '≥10R%': (a >= 10).mean() * 100,
                '移动止损出场%': trail_exit.mean() * 100,
                '出场平均R_移动止损': a[trail_exit].mean() if trail_exit.any() else np.nan,
                '平均持仓日': dd.mean(),
                'R_0918': a[y <= 2018].mean() if (y <= 2018).any() else np.nan,
                'R_1923': a[(y >= 2019) & (y <= 2023)].mean() if ((y >= 2019) & (y <= 2023)).any() else np.nan,
                'R_2426': a[y >= 2024].mean() if (y >= 2024).any() else np.nan,
            })
    return pd.DataFrame(rows)


TRAILS = [.02, .03, .04, .05, .06, .07, .08, .10, .12, .15, .20, .25, .30]
ARMS = [0, 1.0, 2.0]

m35 = (W >= .03) & (W < .05)
print('\n== 3-5% 子集：完整网格 ==')
df35 = batch(m35, TRAILS, ARMS, label='3-5%')
print(df35.round(3).to_string(index=False))

print('\n== 全样本：完整网格 ==')
dfall = batch(np.ones(N, bool), TRAILS, ARMS, label='全样本')
print(dfall.round(3).to_string(index=False))

res = pd.concat([df35, dfall], ignore_index=True)
res.to_csv(os.path.join(OUT, 'trailing_grid.csv'), index=False, encoding='utf-8-sig')

# ---------- Q1: 期望转正所需的回撤容忍度 ----------
print('\n== Q1 期望R>0 所需的最小回撤容忍度 ==')
crit = []
for lab, d in (('3-5%', df35), ('全样本', dfall)):
    for arm in d['启动'].unique():
        s = d[d['启动'] == arm].sort_values('回撤容忍%')
        pos = s[s['期望R'] > 0]
        crit.append({'子集': lab, '启动': arm,
                     '最小正值容忍%': pos['回撤容忍%'].min() if len(pos) else np.nan,
                     '该点期望R': pos['期望R'].iloc[0] if len(pos) else np.nan,
                     '基准(最紧2%)期望R': s['期望R'].iloc[0]})
print(pd.DataFrame(crit).round(3).to_string(index=False))

# ---------- Q2: 保本所需最小平均止盈 (breakeven) ----------
print('\n== Q2 保本所需平均盈利R（按胜率） ==')
be = pd.DataFrame({'胜率%': [20, 25, 30, 35, 40, 45, 50, 55, 60],
                   'breakeven平均盈利R': [(1 - p / 100) / (p / 100) for p in [20, 25, 30, 35, 40, 45, 50, 55, 60]]})
print(be.round(2).to_string(index=False))
be.to_csv(os.path.join(OUT, 'breakeven.csv'), index=False, encoding='utf-8-sig')

# 各 trailing 设置实际锁住的 R vs 需要的最小 R
print('\n== 实际平均止盈R vs 保本线（3-5%子集） ==')
t35 = df35.copy()
t35['保本所需R'] = (1 - t35['胜率%'] / 100) / (t35['胜率%'] / 100)
t35['余量R'] = t35['期望R']
print(t35[['启动', '回撤容忍%', '胜率%', '保本所需R', '期望R', '≥5R%', '平均持仓日']].round(3).to_string(index=False))

# ---------- Q3: 太紧的 trailing 砍掉了什么 ----------
print('\n== Q3 被提前砍掉的右尾 ==')
idx35 = np.flatnonzero(m35)
get = {}
for t in [.02, .05, .08, .12, .20]:
    R = np.array([run(k, t, 0)[0] for k in idx35])
    get[t] = R
base60 = np.array([run(k, .99, 0)[0] for k in idx35])   # 近乎不移动，等于60日持有
for t, R in get.items():
    ok = np.isfinite(R) & np.isfinite(base60)
    big = base60[ok] >= 5
    print(f'trail={t*100:4.0f}%  期望R={R[ok].mean():.3f}  ≥5R占比={(R[ok]>=5).mean()*100:5.1f}%  '
          f'本可≥5R的单子里被砍成<3R的比例={((R[ok][big] < 3).mean()*100 if big.any() else np.nan):5.1f}%  '
          f'(样本{big.sum()}个)')

# ---------- 图21: 期望R vs 回撤容忍度 ----------
fig, axes = plt.subplots(1, 2, figsize=(14, 5.4))
for ax, d, ttl in ((axes[0], df35, f'3-5% 止损子集 (n={int(m35.sum())})'),
                   (axes[1], dfall, f'全样本 (n={N})')):
    for arm, c, mk in (('立即', RED, 'o'), ('1R后', BLUE, 's'), ('2R后', GREEN, '^')):
        s = d[d['启动'] == arm].sort_values('回撤容忍%')
        ax.plot(s['回撤容忍%'], s['期望R'], marker=mk, ms=4, lw=1.8, color=c, label=f'浮盈{arm}启动')
    ax.axhline(0, color='k', lw=1.1, ls='--')
    ax.set_xlabel('移动止盈回撤容忍度（从最高收盘回落 %）')
    ax.set_ylabel('期望 R（每笔）')
    ax.set_title(ttl, fontsize=11)
    ax.legend(fontsize=8.5)
    ax.grid(alpha=.25)
fig.suptitle('动态止盈：回撤容忍度越紧，期望越差（零线以下=亏钱）', fontsize=13)
fig.tight_layout()
fig.savefig(os.path.join(FIG, 'fig21_trailing_grid.png'), dpi=150, bbox_inches='tight')
plt.close(fig)

# ---------- 图22: 胜率与右尾的权衡 ----------
fig, axes = plt.subplots(1, 2, figsize=(14, 5.2))
for ax, d, ttl in ((axes[0], df35, '3-5% 止损子集'), (axes[1], dfall, '全样本')):
    for arm, c, mk in (('立即', RED, 'o'), ('1R后', BLUE, 's'), ('2R后', GREEN, '^')):
        s = d[d['启动'] == arm].sort_values('回撤容忍%')
        ax.plot(s['回撤容忍%'], s['胜率%'], marker=mk, ms=4, lw=1.8, color=c, label=f'胜率·{arm}启动')
        ax2 = ax
    ax.set_xlabel('移动止盈回撤容忍度（%）'); ax.set_ylabel('胜率 %')
    ax.set_title(ttl, fontsize=11); ax.legend(fontsize=8, loc='upper left'); ax.grid(alpha=.25)
    ax3 = ax.twinx()
    for arm, c in (('立即', RED), ('1R后', BLUE), ('2R后', GREEN)):
        s = d[d['启动'] == arm].sort_values('回撤容忍%')
        ax3.plot(s['回撤容忍%'], s['≥5R%'], ls=':', lw=1.3, color=c, alpha=.75)
    ax3.set_ylabel('≥5R 占比 %（虚线）')
fig.suptitle('加宽容忍度：胜率与右尾同时上升，但持仓时间变长', fontsize=13)
fig.tight_layout()
fig.savefig(os.path.join(FIG, 'fig22_trailing_tradeoff.png'), dpi=150, bbox_inches='tight')
plt.close(fig)

# ---------- 图23: 右尾被砍的可视化 ----------
fig, axes = plt.subplots(1, 2, figsize=(14, 5.2))
ax = axes[0]
labs, means, g5, g3 = [], [], [], []
for t in [.02, .03, .05, .08, .12, .20]:
    R = get.get(t)
    if R is None:
        R = np.array([run(k, t, 0)[0] for k in idx35])
    ok = np.isfinite(R)
    labs.append(f'{t*100:.0f}%'); means.append(R[ok].mean())
    g5.append((R[ok] >= 5).mean() * 100); g3.append((R[ok] >= 3).mean() * 100)
x = np.arange(len(labs)); wd = .38
b1 = ax.bar(x - wd / 2, g3, wd, color=BLUE, alpha=.85, label='≥3R 占比')
b2 = ax.bar(x + wd / 2, g5, wd, color=RED, alpha=.85, label='≥5R 占比')
ax.set_xticks(x); ax.set_xticklabels(labs)
ax.set_xlabel('移动止盈回撤容忍度'); ax.set_ylabel('占比 %')
ax.set_title('(a) 容忍度越紧，右尾被砍得越干净', fontsize=11)
ax.legend(fontsize=9); ax.grid(alpha=.25, axis='y')
for b in list(b1) + list(b2):
    ax.text(b.get_x() + b.get_width() / 2, b.get_height() + .3, f'{b.get_height():.1f}',
            ha='center', fontsize=7.5)

ax = axes[1]
ax.bar(x, means, .55, color=[GREEN if m > 0 else RED for m in means], alpha=.85)
ax.axhline(0, color='k', lw=1)
ax.set_xticks(x); ax.set_xticklabels(labs)
ax.set_xlabel('移动止盈回撤容忍度'); ax.set_ylabel('期望 R')
ax.set_title('(b) 3-5% 子集：过紧的移动止盈期望直接为负', fontsize=11)
ax.grid(alpha=.25, axis='y')
for i, m in enumerate(means):
    ax.text(i, m + (0.02 if m > 0 else -0.04), f'{m:.3f}', ha='center', fontsize=8,
            va='bottom' if m > 0 else 'top')
fig.tight_layout()
fig.savefig(os.path.join(FIG, 'fig23_tail_cut.png'), dpi=150, bbox_inches='tight')
plt.close(fig)

print('\n图已生成: fig21_trailing_grid / fig22_trailing_tradeoff / fig23_tail_cut')
print('CSV: trailing_grid.csv, breakeven.csv')
