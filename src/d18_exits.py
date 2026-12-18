# -*- coding: utf-8 -*-
"""
d18_exits.py — 3-5% 窄止损下，用「出场规则」把单笔盈利做大
规则空间：固定持有 / 保本止损 / 移动止损 / 目标止盈 / 组合
纪律：规则在训练段(≤2018)挑选，测试段(≥2019)验证；同日同股票去重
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
pd.set_option('display.width', 240)

ROOT = r'E:\00_programing\A股数据\research\pullback_strength'
OUT = os.path.join(ROOT, '05_breakout_setup')
FIGS = os.path.join(OUT, 'figs')
H = 60
RED, GREEN, BLUE, ORANGE, GRAY = '#d64545', '#2e9e6b', '#3b6fd4', '#e08a2e', '#8a8a8a'

ev = pd.read_parquet(os.path.join(OUT, 'setup_events_scored.parquet'))
ev = ev[(ev['width'] >= .03) & (ev['width'] < .05)].reset_index(drop=True)
N = len(ev)
fl = ev[[f'fl{h}' for h in range(1, H + 1)]].to_numpy(np.float64)
fc = ev[[f'fc{h}' for h in range(1, H + 1)]].to_numpy(np.float64)
fo = ev[[f'fo{h}' for h in range(1, H + 1)]].to_numpy(np.float64)
E = ev['entry'].to_numpy(); P = ev['pivot'].to_numpy(); W = ev['width'].to_numpy()
YR = pd.to_numeric(ev['year'], errors='coerce').to_numpy()
print(f'3-5% 子集 {N} 个事件')


def simulate(be_at=None, be_off=0.0, trail_at=None, trail_dist=None, target=None, hold=60):
    """
    be_at   : 收盘涨到 entry+be_at*R 后，止损上移到 entry*(1-be_off)（breakeven）
    trail_at: 收盘涨到 entry+trail_at*R 后，启动移动止损（取 max(前高止损, 收盘-trail_dist*R)）
    target  : 收盘触及 entry+target*R 即止盈（收盘价成交）
    hold    : 最长持有天数
    """
    R0 = E - P
    r = np.full(N, np.nan); days = np.full(N, np.nan)
    for k in range(N):
        rk = R0[k]
        if not np.isfinite(rk) or rk <= 0:
            continue
        stop = P[k]; armed_be = False; armed_tr = False
        hmax = min(hold, H)
        for h in range(hmax):
            c = fc[k, h]; lo = fl[k, h]
            if not np.isfinite(c):
                break
            # 先判止损（保守：当日先破止损）
            if np.isfinite(lo) and lo < stop:
                px = fo[k, h]
                px = px if (np.isfinite(px) and px < stop) else stop
                r[k] = (px - E[k]) / rk; days[k] = h + 1
                break
            # 止盈
            if target is not None and c >= E[k] + target * rk:
                r[k] = (c - E[k]) / rk; days[k] = h + 1
                break
            # 保本
            if (be_at is not None) and (not armed_be) and c >= E[k] + be_at * rk:
                armed_be = True; stop = max(stop, E[k] * (1 - be_off))
            # 移动止损
            if (trail_at is not None) and c >= E[k] + trail_at * rk:
                armed_tr = True
            if armed_tr:
                stop = max(stop, c - trail_dist * rk)
        else:
            pass
        if np.isfinite(r[k]):
            continue
        # 到期/数据结束
        h = min(hmax, H) - 1
        v = fc[k, h]
        while not np.isfinite(v) and h > 0:
            h -= 1; v = fc[k, h]
        if np.isfinite(v):
            r[k] = (v - E[k]) / rk; days[k] = h + 1
    return r, days


def stat(r, days, mask=None):
    a = r if mask is None else r[mask]
    d = days if mask is None else days[mask]
    a = a[np.isfinite(a)]
    if len(a) < 25:
        return None
    return {'n': len(a), '胜率%': (a > 0).mean() * 100, '期望R': a.mean(),
            '中位R': np.median(a), '≥3R%': (a >= 3).mean() * 100,
            '≥5R%': (a >= 5).mean() * 100, '最惨R': a.min(), 'p95R': np.percentile(a, 95),
            '平均持有': np.nanmean(d)}


RULES = [
    ('固定10日', dict(hold=10)),
    ('固定15日', dict(hold=15)),
    ('固定20日', dict(hold=20)),
    ('固定30日', dict(hold=30)),
    ('固定40日', dict(hold=40)),
    ('保本@1R·20日', dict(be_at=1.0, hold=20)),
    ('保本@1R·40日', dict(be_at=1.0, hold=40)),
    ('保本@0.5R·20日', dict(be_at=0.5, hold=20)),
    ('保本@1R(-0.5%)·30日', dict(be_at=1.0, be_off=0.005, hold=30)),
    ('移动1R@1R·40日', dict(trail_at=1.0, trail_dist=1.0, hold=40)),
    ('移动1.5R@1R·40日', dict(trail_at=1.0, trail_dist=1.5, hold=40)),
    ('移动2R@1R·60日', dict(trail_at=1.0, trail_dist=2.0, hold=60)),
    ('移动1.5R@2R·60日', dict(trail_at=2.0, trail_dist=1.5, hold=60)),
    ('止盈3R·20日', dict(target=3.0, hold=20)),
    ('止盈5R·40日', dict(target=5.0, hold=40)),
    ('保本+止盈5R·40日', dict(be_at=1.0, target=5.0, hold=40)),
    ('保本+移动1.5R·60日', dict(be_at=1.0, trail_at=1.5, trail_dist=1.5, hold=60)),
]

trm = YR <= 2018; tem = YR >= 2019
rows = []; cache = {}
for name, kw in RULES:
    r, d = simulate(**kw)
    cache[name] = (r, d)
    a, b, c = stat(r, d), stat(r, d, trm), stat(r, d, tem)
    if a is None or b is None or c is None:
        continue
    rows.append({'规则': name, 'n': a['n'], '胜率%': a['胜率%'], '期望R': a['期望R'],
                 '中位R': a['中位R'], '≥3R%': a['≥3R%'], '≥5R%': a['≥5R%'],
                 'p95R': a['p95R'], '最惨R': a['最惨R'], '平均持有': a['平均持有'],
                 'R_训练': b['期望R'], 'R_测试': c['期望R'],
                 '胜率_测试': c['胜率%'], '持有_测试': c['平均持有']})
tab = pd.DataFrame(rows).sort_values('期望R', ascending=False)
tab.to_csv(os.path.join(OUT, 'exit_rules.csv'), index=False, encoding='utf-8-sig')
print('\n=== 出场规则（3-5% 止损）===')
print(tab.round(2).to_string(index=False))

# ---------- 图：规则对比 ----------
fig, axes = plt.subplots(1, 3, figsize=(19.5, 5.9))
ax = axes[0]
t2 = tab.sort_values('期望R')
y = np.arange(len(t2))
ax.barh(y, t2['期望R'], color=[GREEN if v >= t2['期望R'].iloc[len(t2)//2] else BLUE for v in t2['期望R']],
       height=.62)
for i, (v, w_, s) in enumerate(zip(t2['期望R'], t2['胜率%'], t2['≥5R%'])):
    ax.text(v + .01, i, f'{v:.2f}R · 胜{w_:.0f}% · ≥5R {s:.0f}%', va='center', fontsize=8)
ax.set_yticks(y); ax.set_yticklabels(t2['规则'], fontsize=8.5)
ax.axvline(tab.loc[tab['规则'] == '固定20日', '期望R'].iloc[0], color=RED, ls='--', lw=1.2)
ax.set_xlabel('期望 R'); ax.grid(axis='x', alpha=.3)
ax.set_title('(a) 出场规则的期望R（红虚线=固定20日）', fontsize=12.5, fontweight='bold')

ax = axes[1]
ax.scatter(tab['R_训练'], tab['R_测试'], s=70, color=BLUE, alpha=.75)
for _, r in tab.iterrows():
    ax.annotate(r['规则'], (r['R_训练'], r['R_测试']), fontsize=7.5,
                textcoords='offset points', xytext=(5, 3))
lim = [min(tab['R_训练'].min(), tab['R_测试'].min()) - .1, max(tab['R_训练'].max(), tab['R_测试'].max()) + .1]
ax.plot(lim, lim, 'k--', lw=1, alpha=.5)
ax.set_xlabel('训练段(2009-2018) 期望R'); ax.set_ylabel('测试段(2019-2026) 期望R')
ax.grid(alpha=.3); ax.set_title('(b) 样本外一致性（越靠上越可信）', fontsize=12.5, fontweight='bold')

ax = axes[2]
for name, c in [('固定20日', GRAY), ('保本@1R·40日', BLUE),
                ('移动1.5R@1R·40日', GREEN), ('止盈5R·40日', ORANGE)]:
    if name not in cache:
        continue
    r, _ = cache[name]
    a = r[np.isfinite(r)]
    xs = np.linspace(-1.2, 12, 200)
    ax.plot(xs, [(a <= x).mean() * 100 for x in xs], lw=2, color=c, label=f'{name}（均值{a.mean():.2f}R）')
ax.axvline(0, color='k', lw=.8); ax.set_xlabel('R 倍数'); ax.set_ylabel('累计占比 %')
ax.legend(fontsize=8.5); ax.grid(alpha=.3)
ax.set_title('(c) R 分布累积曲线：右尾谁更长', fontsize=12.5, fontweight='bold')
fig.suptitle('3-5% 窄止损下，出场规则比入场过滤更能提高单笔盈利', fontsize=15, fontweight='bold', y=1.02)
fig.tight_layout(); fig.savefig(os.path.join(FIGS, 'fig17_exit_rules.png'), dpi=140, bbox_inches='tight')
plt.close(fig)
print('\n图 -> figs/fig17_exit_rules.png')
