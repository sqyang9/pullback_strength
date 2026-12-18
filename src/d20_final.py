# -*- coding: utf-8 -*-
"""
d20_final.py — 3-5% 窄止损：把单笔盈利做到什么水平（入场过滤 × 出场规则）
纪律：所有条件用三段独立样本检验（2009-18 / 2019-23 / 2024-26），只认同向
"""
import os, sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy import stats

sys.stdout.reconfigure(encoding='utf-8', errors='replace')
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei']
plt.rcParams['axes.unicode_minus'] = False
pd.set_option('display.width', 240)

ROOT = r'E:\00_programing\A股数据\research\pullback_strength'
OUT = os.path.join(ROOT, '05_breakout_setup')
FIGS = os.path.join(OUT, 'figs')
H = 60
RED, GREEN, BLUE, ORANGE, GRAY, PURPLE = '#d64545', '#2e9e6b', '#3b6fd4', '#e08a2e', '#8a8a8a', '#8b5cc7'

ev = pd.read_parquet(os.path.join(OUT, 'setup_events_scored.parquet'))
ev = ev[(ev['width'] >= .03) & (ev['width'] < .05)].reset_index(drop=True)
fe = pd.read_parquet(os.path.join(ROOT, '02_build', 'features.parquet'))
fe = fe[['sym', 'd1', 'macd_hist', 'atr_pct', 'ph_age', 'box_h60', 'n_sig', 'price_log']]
ev = ev.merge(fe, on=['sym', 'd1'], how='left')
N = len(ev)
fl = ev[[f'fl{h}' for h in range(1, H + 1)]].to_numpy(np.float64)
fc = ev[[f'fc{h}' for h in range(1, H + 1)]].to_numpy(np.float64)
fo = ev[[f'fo{h}' for h in range(1, H + 1)]].to_numpy(np.float64)
E = ev['entry'].to_numpy(); P = ev['pivot'].to_numpy(); W = ev['width'].to_numpy()
YR = pd.to_numeric(ev['year'], errors='coerce').to_numpy()
print(f'3-5% 子集 {N} 个事件')


def sim(target=None, hold=20):
    R0 = E - P; r = np.full(N, np.nan); d = np.full(N, np.nan)
    for k in range(N):
        rk = R0[k]
        if not np.isfinite(rk) or rk <= 0:
            continue
        stop = P[k]; done = False
        for h in range(min(hold, H)):
            c = fc[k, h]; lo = fl[k, h]
            if not np.isfinite(c):
                break
            if np.isfinite(lo) and lo < stop:
                px = fo[k, h]
                px = px if (np.isfinite(px) and px < stop) else stop
                r[k] = (px - E[k]) / rk; d[k] = h + 1; done = True; break
            if target is not None and c >= E[k] + target * rk:
                r[k] = (c - E[k]) / rk; d[k] = h + 1; done = True; break
        if not done:
            h = min(hold, H) - 1; v = fc[k, h]
            while not np.isfinite(v) and h > 0:
                h -= 1; v = fc[k, h]
            if np.isfinite(v):
                r[k] = (v - E[k]) / rk; d[k] = h + 1
    return r, d


MASKS = {
    '基准（无条件）': np.ones(N, bool),
    'MACD多头': (ev['macd_hist'].to_numpy() > 0),
    '止损≥1.2×ATR': (W / ev['atr_pct'].to_numpy() >= 1.2),
    '前高≤10日': (ev['ph_age'].to_numpy() <= 10),
    '箱体窄<25%': (ev['box_h60'].to_numpy() < .25),
    '低价<10元': (ev['price_log'].to_numpy() < 1),
    '共振≥20只': (ev['n_sig'].to_numpy() >= 20),
}
EXITS = [(None, 20, '20日'), (None, 30, '30日'), (None, 40, '40日'),
         (3.0, 40, '3R止盈·40日'), (5.0, 40, '5R止盈·40日')]

# ---------- 表1：入场过滤 × 出场规则 ----------
rows = []
cache = {}
for tg, hold, lab in EXITS:
    r, d = sim(tg, hold)
    cache[lab] = (r, d)
    for name, m in MASKS.items():
        a = r[m]; a = a[np.isfinite(a)]
        if len(a) < 40:
            continue
        p1 = r[m & (YR <= 2018)]; p1 = p1[np.isfinite(p1)]
        p2 = r[m & (YR >= 2019) & (YR <= 2023)]; p2 = p2[np.isfinite(p2)]
        p3 = r[m & (YR >= 2024)]; p3 = p3[np.isfinite(p3)]
        rows.append({'出场': lab, '入场过滤': name, 'n': len(a),
                     '占比%': len(a) / N * 100, '胜率%': (a > 0).mean() * 100,
                     '期望R': a.mean(), '中位R': np.median(a),
                     '≥3R%': (a >= 3).mean() * 100, '≥5R%': (a >= 5).mean() * 100,
                     'R_0918': p1.mean(), 'R_1923': p2.mean(), 'R_2426': p3.mean(),
                     '三段全正': bool(min(p1.mean(), p2.mean(), p3.mean()) > 0)})
tab = pd.DataFrame(rows)
tab.to_csv(os.path.join(OUT, 'setup_35_grid.csv'), index=False, encoding='utf-8-sig')

base20 = tab[(tab['出场'] == '20日') & (tab['入场过滤'] == '基准（无条件）')]
print('\n=== 基准（3-5% 止损，持有20日）===')
print(base20[['n', '胜率%', '期望R', '中位R', '≥3R%', '≥5R%', 'R_0918', 'R_1923', 'R_2426']].round(3).to_string(index=False))

print('\n=== 入场过滤效果（20日口径）===')
print(tab[tab['出场'] == '20日'][['入场过滤', 'n', '期望R', '胜率%', 'R_0918', 'R_1923', 'R_2426', '三段全正']]
      .round(3).to_string(index=False))

print('\n=== 出场规则效果（基准口径）===')
print(tab[tab['入场过滤'] == '基准（无条件）'][['出场', '胜率%', '期望R', '≥3R%', '≥5R%', 'R_0918', 'R_1923', 'R_2426']]
      .round(3).to_string(index=False))

# ---------- 显著性 & 置信区间 ----------
def boot_ci(a, n=5000):
    rng = np.random.default_rng(11)
    bs = rng.choice(a, (n, len(a)), replace=True).mean(1)
    return np.percentile(bs, 2.5), np.percentile(bs, 97.5)

CAND = [('基准', np.ones(N, bool)), ('MACD多头', MASKS['MACD多头']),
        ('止损≥1.2×ATR', MASKS['止损≥1.2×ATR']), ('MACD+1.2ATR', MASKS['MACD多头'] & MASKS['止损≥1.2×ATR']),
        ('共振≥20只', MASKS['共振≥20只']), ('低价<10元', MASKS['低价<10元'])]
r20 = cache['20日'][0]
sig = []
for name, m in CAND:
    a = r20[m]; a = a[np.isfinite(a)]
    lo_, hi_ = boot_ci(a)
    t, p = stats.ttest_1samp(a, 0)
    sig.append({'条件': name, 'n': len(a), '期望R': a.mean(), 'CI下': lo_, 'CI上': hi_,
                'p(≠0)': p, 'p(>基准)': stats.ttest_ind(a, r20[np.isfinite(r20)], equal_var=False)[1]})
sig = pd.DataFrame(sig)
sig.to_csv(os.path.join(OUT, 'setup_35_sig.csv'), index=False, encoding='utf-8-sig')
print('\n=== 显著性（bootstrap 95%CI, 5000次）===')
print(sig.round(3).to_string(index=False))

# ================= 图 =================
# fig18 森林图 + 出场规则
fig, axes = plt.subplots(1, 2, figsize=(15.5, 5.8), gridspec_kw={'width_ratios': [1.15, 1]})
ax = axes[0]
s2 = sig[sig['条件'] != '基准'].sort_values('期望R')
y = np.arange(len(s2))
ax.errorbar(s2['期望R'], y, xerr=[s2['期望R'] - s2['CI下'], s2['CI上'] - s2['期望R']],
            fmt='o', color=BLUE, ecolor=GRAY, capsize=4, ms=8, lw=1.6)
ax.axvline(sig.loc[sig['条件'] == '基准', '期望R'].iloc[0], color=RED, ls='--', lw=1.3)
ax.axvline(0, color='k', lw=.8, alpha=.5)
for i, (v, n_, p_) in enumerate(zip(s2['期望R'], s2['n'], s2['p(≠0)'])):
    ax.text(v, i + .22, f'{v:.2f}R (n={n_}, p={p_:.2f})', fontsize=8.5, ha='center')
ax.set_yticks(y); ax.set_yticklabels(s2['条件'], fontsize=10)
ax.set_xlabel('期望 R（95% 置信区间）'); ax.grid(axis='x', alpha=.3)
ax.set_title('(a) 入场过滤：置信区间都与基准大幅重叠', fontsize=12.5, fontweight='bold')

ax = axes[1]
t3 = tab[tab['入场过滤'] == '基准（无条件）'].set_index('出场').loc[[e[2] for e in EXITS]]
x = np.arange(len(t3))
ax.bar(x, t3['期望R'], .5, color=[GRAY, BLUE, GREEN, ORANGE, PURPLE][:len(t3)])
for i, (v, g5) in enumerate(zip(t3['期望R'], t3['≥5R%'])):
    ax.text(i, v + .008, f'{v:.2f}R', ha='center', fontsize=10)
    ax.text(i, v / 2, f'≥5R\n{g5:.1f}%', ha='center', fontsize=8.5, color='white')
ax.set_xticks(x); ax.set_xticklabels(t3.index)
ax.set_ylabel('期望 R'); ax.grid(axis='y', alpha=.3); ax.set_ylim(0, max(t3['期望R']) * 1.22)
ax.set_title('(b) 出场规则：拉长持有/设5R止盈能垫高右尾', fontsize=12.5, fontweight='bold')
fig.suptitle('3-5% 窄止损下，单笔盈利的天花板在哪里', fontsize=15, fontweight='bold', y=1.02)
fig.tight_layout(); fig.savefig(os.path.join(FIGS, 'fig18_setup35.png'), dpi=140, bbox_inches='tight')
plt.close(fig)

# fig19 三段一致性 + 分布
fig, axes = plt.subplots(1, 3, figsize=(19.5, 5.8))
ax = axes[0]
best = ['基准（无条件）', 'MACD多头', '止损≥1.2×ATR', '共振≥20只']
s3 = tab[tab['出场'] == '20日'].set_index('入场过滤').loc[best]
x = np.arange(3); wd = .2
for i, (nm, c) in enumerate(zip(best, [GRAY, BLUE, GREEN, ORANGE])):
    vals = [s3.loc[nm, 'R_0918'], s3.loc[nm, 'R_1923'], s3.loc[nm, 'R_2426']]
    ax.bar(x + (i - 1.5) * wd, vals, wd, color=c, label=nm)
ax.axhline(0, color='k', lw=.9)
ax.set_xticks(x); ax.set_xticklabels(['2009-2018', '2019-2023', '2024-2026'])
ax.set_ylabel('期望 R'); ax.legend(fontsize=8.5); ax.grid(axis='y', alpha=.3)
ax.set_title('(a) 三段样本一致性', fontsize=12.5, fontweight='bold')

ax = axes[1]
for lab, c in [('20日', GRAY), ('40日', BLUE), ('5R止盈·40日', PURPLE)]:
    a = cache[lab][0]; a = a[np.isfinite(a)]
    xs = np.linspace(-1.1, 10, 220)
    ax.plot(xs, [(a <= v).mean() * 100 for v in xs], lw=2, color=c, label=f'{lab}（均值{a.mean():.2f}R）')
ax.axvline(0, color='k', lw=.8); ax.set_xlabel('R 倍数'); ax.set_ylabel('累计占比 %')
ax.legend(fontsize=9); ax.grid(alpha=.3); ax.set_title('(b) R 累积分布', fontsize=12.5, fontweight='bold')

ax = axes[2]
m = MASKS['MACD多头']
for mk, c, lb in [(~m, GRAY, '非MACD多头'), (m, BLUE, 'MACD多头')]:
    a = r20[mk]; a = a[np.isfinite(a)]
    ax.hist(np.clip(a, -1.2, 8), bins=70, histtype='step', lw=1.8, color=c, density=True,
            label=f'{lb}（n={len(a)}, 均值{a.mean():.2f}R）')
ax.axvline(0, color='k', lw=.8); ax.set_xlabel('R 倍数'); ax.set_ylabel('密度')
ax.legend(fontsize=9); ax.grid(alpha=.3)
ax.set_title('(c) MACD 多头把右尾拉厚了', fontsize=12.5, fontweight='bold')
fig.tight_layout(); fig.savefig(os.path.join(FIGS, 'fig19_consistency.png'), dpi=140, bbox_inches='tight')
plt.close(fig)
print('\n图 -> fig18_setup35.png fig19_consistency.png')
