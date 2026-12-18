"""止损后修复 → 二次入场：统计与出图（d29）"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = r'E:\00_programing\A股数据\research\pullback_strength'
OUT = os.path.join(ROOT, '05_breakout_setup')
FIG = os.path.join(OUT, 'figs')
os.makedirs(FIG, exist_ok=True)

plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False
RED, GREEN, BLUE, ORANGE, GRAY, PURPLE = '#d64545', '#2e9e6b', '#3b6fd4', '#e08a2e', '#8a8a8a', '#7b52ab'


def ci(a, n=2000, seed=7):
    a = np.asarray(pd.Series(a).dropna(), float)
    if len(a) < 5:
        return np.nan, np.nan
    rng = np.random.default_rng(seed)
    bs = np.array([a[rng.integers(0, len(a), len(a))].mean() for _ in range(n)])
    return np.percentile(bs, 2.5), np.percentile(bs, 97.5)


ev = pd.read_parquet(os.path.join(OUT, 'reentry_events.parquet'))
v3 = pd.read_parquet(os.path.join(OUT, 'reentry_v3.parquet'))
fin = pd.read_parquet(os.path.join(OUT, 'reentry_final.parquet'))
c4 = v3[v3['tag'] == 'C4 修复日入·前高-1ATR'].copy()

# ============ fig27 修复全景 ============
fig, axes = plt.subplots(1, 3, figsize=(17.5, 5.0))

# (a) 修复耗时分布
ax = axes[0]
rd = ev.loc[ev['repair'], 'repair_days'].clip(1, 25)
cnt = rd.value_counts().sort_index()
cols = [ORANGE if 2 <= k <= 5 else '#c9c9c9' for k in cnt.index]
ax.bar(cnt.index, cnt.values, color=cols, width=.85)
ax.set_xlabel('止损后第几个交易日收复前高（修复耗时）')
ax.set_ylabel('事件数')
ax.set_title('(a) 修复速度：多数在 1-2 日内收复', fontsize=12)
ax.axvspan(1.5, 5.5, color=ORANGE, alpha=.10)
ax.text(3.5, ax.get_ylim()[1] * .93, '2-5日\n交易窗口', ha='center', color=ORANGE, fontsize=10)
ax.grid(axis='y', alpha=.25)

# (b) 分组的期望R与胜率
ax = axes[1]
bins = [0, 1, 2, 3, 5, 10, 60]
labs = ['1日', '2日', '3日', '4-5日', '6-10日', '>10日']
c4['g'] = pd.cut(c4['repair_days'], bins, labels=labs)
st = c4.groupby('g', observed=True)['R'].agg(['size', 'mean']).reindex(labs)
win = c4.groupby('g', observed=True)['R'].apply(lambda s: (s > 0).mean() * 100).reindex(labs)
err = []
for lab in labs:
    a = c4.loc[c4['g'] == lab, 'R']
    lo, hi = ci(a)
    err.append([st.loc[lab, 'mean'] - lo, hi - st.loc[lab, 'mean']])
err = np.array(err).T
bc = [ORANGE if l in ('2日', '3日', '4-5日') else '#b0b7c3' for l in labs]
ax.bar(range(len(labs)), st['mean'], color=bc, width=.65, yerr=err, capsize=4,
       error_kw=dict(ecolor='#555', lw=1))
ax.axhline(0, color='k', lw=1)
for i, (m, w, n) in enumerate(zip(st['mean'], win, st['size'])):
    ax.text(i, m + (err[1][i] if m > 0 else -err[0][i]) * 1.05 + .03, f'{m:+.2f}R\n胜率{w:.0f}%',
            ha='center', fontsize=8.6)
ax.set_xticks(range(len(labs)))
ax.set_xticklabels([f'{l}\nn={int(n)}' for l, n in zip(labs, st['size'])], fontsize=9)
ax.set_ylabel('二次入场期望 R（止损=前高一1×ATR）')
ax.set_title('(b) 修复越快越好：2-5 日是平台区', fontsize=12)
ax.grid(axis='y', alpha=.25)

# (c) 三段样本
ax = axes[2]
seg = {'2009-2018': (c4['year'] <= 2018), '2019-2023': c4['year'].between(2019, 2023),
       '2024-2026': (c4['year'] >= 2024)}
x = np.arange(len(labs)); wd = .26
for i, (name, m) in enumerate(seg.items()):
    vals = [c4.loc[m & (c4['g'] == l), 'R'].mean() for l in labs]
    ax.bar(x + (i - 1) * wd, vals, wd, label=name,
           color=[BLUE, ORANGE, GREEN][i], alpha=.9)
ax.axhline(0, color='k', lw=1)
ax.set_xticks(x); ax.set_xticklabels(labs, fontsize=9)
ax.set_ylabel('期望 R')
ax.set_title('(c) 三段独立样本同向：只有快修复为正', fontsize=12)
ax.legend(fontsize=9, frameon=False)
ax.grid(axis='y', alpha=.25)

plt.tight_layout()
plt.savefig(os.path.join(FIG, 'fig27_repair_overview.png'), dpi=150, bbox_inches='tight')
plt.close()

# ============ fig28 规则对比 ============
fig, axes = plt.subplots(1, 3, figsize=(17.5, 5.0))
ev2 = ev.copy(); ev2['sym'] = ev2['sym'].astype(str).str.zfill(6)
key = ['sym', 'd1', 'repair_date']
extra = ev2[key + ['vol_rep']].drop_duplicates(key)
vv = v3.merge(extra, on=key, how='left')
sub = vv[(vv['repair_days'].between(2, 5)) & (vv['vol_rep'] < 1.2)]

# (a) 四种止损放置
ax = axes[0]
order = ['C1 修复日入·固定4%止损', 'C2 修复日入·前高下1%',
         'C3 修复日入·前高-0.5ATR', 'C4 修复日入·前高-1ATR']
labs2 = ['固定4%', '前高下1%', '前高-0.5ATR', '前高-1ATR ★']
ms = [sub.loc[sub['tag'] == t, 'R'].mean() for t in order]
ws = [(sub.loc[sub['tag'] == t, 'R'] > 0).mean() * 100 for t in order]
ns = [int((sub['tag'] == t).sum()) for t in order]
ax.bar(range(4), ms, color=[GRAY, GRAY, GRAY, BLUE], width=.62)
ax.axhline(0, color='k', lw=1)
for i, (m, w, n) in enumerate(zip(ms, ws, ns)):
    ax.text(i, m + .02, f'{m:+.2f}R\n胜{w:.0f}%\nn={n}', ha='center', fontsize=9)
ax.set_xticks(range(4)); ax.set_xticklabels(labs2, fontsize=9.5)
ax.set_ylabel('期望 R')
ax.set_title('(a) 止损不能收在前高上，要留 1×ATR 缓冲', fontsize=12)
ax.grid(axis='y', alpha=.25)

# (b) 修复窗口阈值敏感性
ax = axes[1]
wins = [(1, 2), (1, 3), (1, 4), (1, 5), (2, 3), (2, 4), (2, 5), (2, 6), (3, 5), (3, 6)]
xs = [f'{a}-{b}日' for a, b in wins]
allm = [c4.loc[c4['repair_days'].between(a, b), 'R'].mean() for a, b in wins]
s19 = [c4.loc[c4['repair_days'].between(a, b) & c4['year'].between(2019, 2023), 'R'].mean()
       for a, b in wins]
ax.plot(range(len(wins)), allm, 'o-', color=BLUE, lw=2, label='全样本')
ax.plot(range(len(wins)), s19, 's--', color=ORANGE, lw=1.8, label='2019-2023（熊段）')
ax.axhline(0, color='k', lw=1)
ax.axvspan(4.5, 8.5, color=ORANGE, alpha=.08)
ax.set_xticks(range(len(wins))); ax.set_xticklabels(xs, rotation=45, fontsize=8.6)
ax.set_ylabel('期望 R')
ax.set_title('(b) 2-5 日不是刀尖：相邻区间同向为正', fontsize=12)
ax.legend(fontsize=9, frameon=False)
ax.grid(alpha=.25)

# (c) 二次入场 R 分布
ax = axes[2]
a = fin['R'].clip(-1.5, 12)
ax.hist(a, bins=80, color=BLUE, alpha=.78)
ax.axvline(0, color='k', lw=1.2)
ax.axvline(-1, color=RED, lw=1.2, ls='--')
ax.text(-1, ax.get_ylim()[1] * .82, ' 止损 -1R', color=RED, fontsize=9)
ax.set_xlabel('二次入场 R 倍数（风险 = 入场价 - (前高-1×ATR)）')
ax.set_ylabel('次数')
ax.set_title(f'(c) 中位 -1R、均值 +0.39R：典型右尾结构（n={len(fin)}）', fontsize=12)
ax.grid(axis='y', alpha=.25)

plt.tight_layout()
plt.savefig(os.path.join(FIG, 'fig28_reentry_rules.png'), dpi=150, bbox_inches='tight')
plt.close()

# ============ fig29 尾部贡献与年份 ============
fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.0))
ax = axes[0]
srt = fin['R'].sort_values(ascending=False).to_numpy()
cum = np.cumsum(srt)
tot = cum[-1]
xs = np.arange(1, len(srt) + 1) / len(srt) * 100
ax.plot(xs, cum / len(srt), color=BLUE, lw=2)
ax.axhline(0, color='k', lw=1)
ax.axvline(10, color=GRAY, ls=':', lw=1.2)
top10 = cum[int(len(srt) * .10)] / len(srt)
ax.annotate(f'前 10% 交易贡献 {top10:.2f}R/笔\n（占全部期望 {top10 / (tot / len(srt)) * 100:.0f}%）',
            xy=(10, top10), xytext=(28, top10 * .55), fontsize=10,
            arrowprops=dict(arrowstyle='->', color=GRAY))
ax.set_xlabel('按 R 从高到低排序的交易占比 (%)')
ax.set_ylabel('累计贡献 / 总笔数（R/笔）')
ax.set_title('(a) 利润高度集中在极少数交易', fontsize=12)
ax.grid(alpha=.25)

ax = axes[1]
gy = fin.groupby('year')['R'].agg(['mean', 'size'])
ax.bar(gy.index, gy['mean'], color=[RED if v > 0 else GREEN for v in gy['mean']], width=.68)
ax.axhline(0, color='k', lw=1)
ax.axhline(fin['R'].mean(), color=BLUE, ls='--', lw=1.3, label=f'全样本均值 {fin["R"].mean():.2f}R')
for y, v in gy['mean'].items():
    ax.text(y, v + (.15 if v > 0 else -.35), f'{v:+.1f}', ha='center', fontsize=7.6)
ax.set_ylabel('期望 R')
ax.set_title('(b) 分年度：牛市年份贡献绝大部分利润', fontsize=12)
ax.legend(fontsize=9, frameon=False)
ax.grid(axis='y', alpha=.25)
plt.tight_layout()
plt.savefig(os.path.join(FIG, 'fig29_reentry_contrib.png'), dpi=150, bbox_inches='tight')
plt.close()

# ============ 控制台输出 ============
print('fig27-29 done')
print('年信号 %.0f 笔，均值 %.3fR，中位 %.2f，胜率 %.1f%%，≥5R %.1f%%，金额均值 %+.2f%%' % (
    len(fin) / 18, fin['R'].mean(), fin['R'].median(), (fin['R'] > 0).mean() * 100,
    (fin['R'] >= 5).mean() * 100, fin['pct'].mean() * 100))
a = fin['R']
print('剔除2014-2015: %.3fR | 5%%截尾均值: %.3fR | 剔除Top1%%: %.3fR' % (
    fin.loc[~fin['year'].isin([2014, 2015]), 'R'].mean(),
    np.mean(np.sort(a)[int(len(a) * .05):int(len(a) * .95)]),
    np.sort(a)[:-int(len(a) * .01)].mean()))
