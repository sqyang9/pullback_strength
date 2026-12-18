# -*- coding: utf-8 -*-
"""
d15_survival.py — 「账户生存」视角：止损窄，到底是保命还是埋雷？
命题（用户）：宁可做错，不能错多，账户经不起连续错。

核心口径：单笔账户损益 = 仓位占账户% × 个股实际涨跌幅
        仓位 = min(风险预算/止损宽度, 仓位上限)
        → 止损越窄，同样 1% 风险要求的仓位越重；跳空时被重仓放大
"""
import os, sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

sys.stdout.reconfigure(encoding='utf-8', errors='replace')
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei']
plt.rcParams['axes.unicode_minus'] = False

ROOT = r'E:\00_programing\A股数据\research\pullback_strength'
OUT  = os.path.join(ROOT, '05_breakout_setup')
FIGS = os.path.join(OUT, 'figs'); os.makedirs(FIGS, exist_ok=True)

RED, GREEN, BLUE, ORANGE, GRAY = '#d64545', '#2e9e6b', '#3b6fd4', '#e08a2e', '#8a8a8a'
H, HOLD = 60, 20

ev = pd.read_parquet(os.path.join(OUT, 'setup_events_scored.parquet'))
N = len(ev)
fl = ev[[f'fl{h}' for h in range(1, H + 1)]].to_numpy(np.float64)
fc = ev[[f'fc{h}' for h in range(1, H + 1)]].to_numpy(np.float64)
fo = ev[[f'fo{h}' for h in range(1, H + 1)]].to_numpy(np.float64)
E  = ev['entry'].to_numpy(np.float64)
P  = ev['pivot'].to_numpy(np.float64)
W  = ev['width'].to_numpy(np.float64)
YEAR = ev['year'].to_numpy()


def exits_for(stop):
    """跳空感知：开盘已破止损则按开盘价成交"""
    ok = np.isfinite(stop) & (stop < E)
    idx = np.flatnonzero(ok)
    eh = np.zeros(N, np.int16); ep = np.full(N, np.nan)
    for k in idx:
        s = stop[k]; d = 0; px = np.nan
        for h in range(HOLD):
            if np.isfinite(fl[k, h]) and fl[k, h] < s:
                d = h + 1; o = fo[k, h]
                px = o if (np.isfinite(o) and o < s) else s
                break
        if d == 0:
            if np.isfinite(fc[k, HOLD - 1]):
                d, px = HOLD, fc[k, HOLD - 1]
            else:
                last = np.flatnonzero(np.isfinite(fc[k, :HOLD]))
                if len(last) == 0:
                    continue
                d, px = last[-1] + 1, fc[k, last[-1]]
        eh[k], ep[k] = d, px
    return idx, eh, ep


def year_streak(acct, year):
    """每年内最长连亏 → 中位数 / 最差"""
    out = {}; cur = 0
    for a, y in zip(acct, year):
        cur = cur + 1 if a <= 0 else 0
        out[y] = max(out.get(y, 0), cur)
    s = pd.Series(out)
    return (s.median() if len(s) else np.nan), (s.max() if len(s) else np.nan)


def run(mask, stop, risk=0.01, cap=1.0):
    """返回逐笔 DataFrame：仓位、账户损益、R"""
    idx, eh, ep = exits_for(stop)
    sel = idx[mask[idx]]
    sel = sel[np.isfinite(ep[sel]) & (eh[sel] > 0)]
    ret = ep[sel] / E[sel] - 1.0
    w = (E[sel] - stop[sel]) / E[sel]
    pos = np.minimum(risk / w, cap)
    return pd.DataFrame({'k': sel, 'year': YEAR[sel], 'ret': ret, 'w': w,
                         'R': ret / w, 'pos': pos, 'acct': pos * ret})


bins = [(0, .02), (.02, .03), (.03, .05), (.05, .07), (.07, .09), (.09, .12), (.12, 9)]
labs = ['<2%', '2-3%', '3-5%', '5-7%', '7-9%', '9-12%', '>12%']

rows = []
for (a, b), lb in zip(bins, labs):
    m = (W >= a) & (W < b)
    for risk, cap, tag in [(0.01, 1.00, '1%风险·不限仓位'),
                           (0.01, 0.25, '1%风险·仓位≤25%'),
                           (0.005, 0.25, '0.5%风险·仓位≤25%')]:
        t = run(m, P, risk, cap)
        med, worst = year_streak(t['acct'], t['year'].astype(int))
        rows.append({'宽度': lb, '方案': tag, 'n': len(t),
                     '胜率%': (t['ret'] > 0).mean() * 100,
                     '每笔期望%': t['acct'].mean() * 100,
                     '单笔最惨%': t['acct'].min() * 100,
                     '超损>2%笔数': int((t['acct'] < -.02).sum()),
                     '年内连亏中位': med, '年内连亏最差': worst,
                     '平均仓位%': t['pos'].mean() * 100,
                     '最大仓位%': t['pos'].max() * 100})
tab = pd.DataFrame(rows)
tab.to_csv(os.path.join(OUT, 'survival_width.csv'), index=False, encoding='utf-8-sig')

base = tab[tab['方案'] == '1%风险·不限仓位'].reset_index(drop=True)
print('=== 止损宽度 × 账户生存（1%风险定仓、跳空感知、持有20日）===')
print(base[['宽度', 'n', '胜率%', '每笔期望%', '单笔最惨%', '超损>2%笔数',
            '年内连亏中位', '年内连亏最差', '平均仓位%']].round(2).to_string(index=False))

# ---------- 图1：连亏结构 ----------
fig, axes = plt.subplots(1, 3, figsize=(19.5, 5.8), gridspec_kw={'width_ratios': [1.05, 1, 1]})

ax = axes[0]
x = np.arange(len(base))
ax.bar(x - .2, base['年内连亏中位'], .38, color=RED, label='一年内最长连亏（中位）')
ax.bar(x + .2, base['年内连亏最差'], .38, color='#e8b4b4', label='最差年份')
for i, r in base.iterrows():
    ax.text(i - .2, r['年内连亏中位'] + .4, f"{r['年内连亏中位']:.0f}", ha='center', fontsize=9, color=RED)
    ax.text(i + .2, r['年内连亏最差'] + .4, f"{r['年内连亏最差']:.0f}", ha='center', fontsize=8.5, color=GRAY)
ax.set_xticks(x); ax.set_xticklabels(base['宽度']); ax.set_xlabel('止损宽度')
ax.set_ylabel('连续亏损笔数'); ax.legend(fontsize=9); ax.grid(axis='y', alpha=.3)
ax.set_title('(a) 止损越窄，一年里要连错多少次', fontsize=12.5, fontweight='bold')

ax = axes[1]
for (a, b), lb, c in zip(bins, labs, [RED, '#e07a7a', ORANGE, '#c9a227', BLUE, '#5b8bbf', GRAY]):
    t = run((W >= a) & (W < b), P)
    s = (t['acct'] <= 0).astype(int).to_numpy()
    hits = {}; run_ = 0
    for v in s:
        if v:
            run_ += 1; hits[run_] = hits.get(run_, 0) + 1
        else:
            run_ = 0
    ks = np.arange(1, 26)
    ax.plot(ks, [hits.get(k, 0) for k in ks], 'o-', color=c, lw=1.5, ms=3.2, label=lb)
ax.set_yscale('log'); ax.set_xlabel('连续亏损笔数 k'); ax.set_ylabel('发生次数（对数）')
ax.legend(fontsize=8, ncol=2, title='止损宽度', title_fontsize=8.5); ax.grid(alpha=.3)
ax.set_title('(b) 连亏 k 次的真实发生频率', fontsize=12.5, fontweight='bold')

ax = axes[2]
for r, c in zip([1.0, 0.5, 0.25], [RED, ORANGE, GREEN]):
    ks = np.arange(1, 41)
    ax.plot(ks, (1 - (1 - r / 100) ** ks) * 100, lw=2.3, color=c, label=f'每笔亏账户{r}%')
ax.axhline(20, color='k', ls='--', lw=1, alpha=.5)
ax.text(1, 21.2, '20%：多数人开始失控的位置', fontsize=9)
for lb, c in [('<2%', RED), ('3-5%', ORANGE), ('>12%', GRAY)]:
    k = base.loc[base['宽度'] == lb, '年内连亏中位'].iloc[0]
    ax.plot([k], [(1 - .99 ** k) * 100], 'o', color=c, ms=10, mfc='none', mew=2)
    ax.annotate(f'{lb}  {k:.0f}连亏 = -{(1-.99**k)*100:.0f}%',
                (k, (1 - .99 ** k) * 100), textcoords='offset points', xytext=(6, 5),
                fontsize=8.5, color=c)
ax.set_xlabel('连续亏损笔数'); ax.set_ylabel('账户回撤 %'); ax.set_ylim(0, 40)
ax.legend(fontsize=9, loc='lower right'); ax.grid(alpha=.3)
ax.set_title('(c) 连亏本身不致命：只要每笔真的只亏1%', fontsize=12.5, fontweight='bold')
fig.suptitle('“账户经不起连续错”—— 先看看连亏到底有多贵', fontsize=15, fontweight='bold', y=1.02)
fig.tight_layout(); fig.savefig(os.path.join(FIGS, 'fig13_streak.png'), dpi=140, bbox_inches='tight'); plt.close(fig)

# ---------- 图2：仓位上限热力图 ----------
caps = [1.00, .50, .30, .20, .15, .10]
fig, axes = plt.subplots(1, 2, figsize=(16, 5.6))
cmap = LinearSegmentedColormap.from_list('rg', ['#2e9e6b', '#e8e8e8', '#e08a2e', '#d64545'])
for ax, field, ttl, vlim in [
        (axes[0], '单笔最惨%', '(a) 单笔最惨账户亏损 %（越红越危险）', 9),
        (axes[1], '每笔期望%', '(b) 每笔期望账户收益 %（越绿越好）', 0.5)]:
    M = np.zeros((len(caps), len(labs)))
    for i, c in enumerate(caps):
        for j, lb in enumerate(labs):
            m = (W >= bins[j][0]) & (W < bins[j][1])
            t = run(m, P, 0.01, c)
            M[i, j] = t['acct'].min() * 100 if field == '单笔最惨%' else t['acct'].mean() * 100
    vmax = vlim if field == '单笔最惨%' else M.max()
    im = ax.imshow(M, cmap=cmap if field != '单笔最惨%' else cmap.reversed(),
                   aspect='auto', vmin=(-vmax if field == '单笔最惨%' else 0), vmax=vmax)
    for i in range(len(caps)):
        for j in range(len(labs)):
            ax.text(j, i, f'{M[i,j]:.1f}', ha='center', va='center', fontsize=9.5,
                    color='white' if abs(M[i, j]) > vmax * .65 else '#222')
    ax.set_xticks(range(len(labs))); ax.set_xticklabels(labs)
    ax.set_yticks(range(len(caps))); ax.set_yticklabels([f'{c*100:.0f}%' for c in caps])
    ax.set_xlabel('止损宽度'); ax.set_ylabel('单票仓位上限'); ax.set_title(ttl, fontsize=12.5, fontweight='bold')
    fig.colorbar(im, ax=ax, shrink=.85)
fig.suptitle('真正的开关是仓位，不是止损：同样的窄止损，加一道仓位上限就不再“错多”',
             fontsize=14.5, fontweight='bold', y=1.03)
fig.tight_layout(); fig.savefig(os.path.join(FIGS, 'fig14_position_cap.png'), dpi=140, bbox_inches='tight'); plt.close(fig)

# ---------- 图3：单笔冲击与跳空 ----------
fig, axes = plt.subplots(1, 3, figsize=(19.5, 5.8))
ax = axes[0]
tp = [run((W >= a) & (W < b), P) for (a, b) in bins]
bp = ax.boxplot([t['acct'] * 100 for t in tp], labels=labs, patch_artist=True, whis=(1, 99),
                showfliers=True, flierprops=dict(marker='.', ms=2.5, alpha=.3, mec=GRAY, mfc=GRAY))
for p, c in zip(bp['boxes'], [RED, '#e07a7a', ORANGE, '#c9a227', BLUE, '#5b8bbf', GRAY]):
    p.set_facecolor(c); p.set_alpha(.45)
ax.axhline(-1, color='k', ls='--', lw=1, alpha=.7)
ax.text(7.35, -1.45, '设计亏损 -1%', fontsize=9, ha='right')
for i, t in enumerate(tp):
    ax.annotate(f"{t['acct'].min()*100:.1f}%", (i + 1, t['acct'].min() * 100),
                textcoords='offset points', xytext=(13, -1), fontsize=8.5, color=RED)
ax.set_ylabel('单笔账户盈亏 %'); ax.set_ylim(-9.5, 5); ax.grid(axis='y', alpha=.3)
ax.set_xlabel('止损宽度')
ax.set_title('(a) 说好只亏1%，窄止损亏到8%', fontsize=12.5, fontweight='bold')

ax = axes[1]
for lb, c in [('<2%', RED), ('3-5%', ORANGE), ('>12%', GRAY)]:
    j = labs.index(lb)
    a = tp[j]['acct'].to_numpy(); loss = a[a < -.01] * 100
    ax.hist(loss, bins=60, histtype='step', lw=1.9, color=c, density=True,
            label=f'{lb}：最惨{loss.min():.1f}%')
ax.set_xlim(-9.5, -.8); ax.set_xlabel('亏损单的账户亏损 %（含跳空穿透）'); ax.set_ylabel('密度')
ax.legend(fontsize=9); ax.grid(alpha=.3)
ax.set_title('(b) 亏损尾部：跳空能穿透到多深', fontsize=12.5, fontweight='bold')

ax = axes[2]
j2 = []
for j, lb in enumerate(labs):
    t = tp[j]
    gate = (t['acct'] < 0)
    j2.append({'桶': lb,
               '超损占比': (t.loc[gate, 'acct'] < -.02).mean() * 100 if gate.any() else 0,
               '仓位': t['pos'].mean() * 100})
j2 = pd.DataFrame(j2)
x = np.arange(len(j2))
ax.bar(x - .2, j2['超损占比'], .38, color=RED, label='亏损单中超损(>2%)占比 %')
ax.bar(x + .2, j2['仓位'] / 6, .38, color=BLUE, alpha=.65, label='平均仓位 % ÷6')
for i, r in j2.iterrows():
    ax.text(i - .2, r['超损占比'] + 1, f"{r['超损占比']:.1f}", ha='center', fontsize=8.5, color=RED)
    ax.text(i + .2, r['仓位'] / 6 + 1, f"{r['仓位']:.0f}", ha='center', fontsize=8.5, color=BLUE)
ax.set_xticks(x); ax.set_xticklabels(j2['桶']); ax.set_xlabel('止损宽度')
ax.legend(fontsize=9); ax.grid(axis='y', alpha=.3)
ax.set_title('(c) 窄止损=重仓=超损比例最高', fontsize=12.5, fontweight='bold')
fig.tight_layout(); fig.savefig(os.path.join(FIGS, 'fig15_shock.png'), dpi=140, bbox_inches='tight'); plt.close(fig)

# ---------- 图4：三方案对比 ----------
fig, axes = plt.subplots(1, 2, figsize=(15, 5.6))
r1 = tab[tab['方案'] == '1%风险·不限仓位'].reset_index(drop=True)
r2 = tab[tab['方案'] == '1%风险·仓位≤25%'].reset_index(drop=True)
r3 = tab[tab['方案'] == '0.5%风险·仓位≤25%'].reset_index(drop=True)
x = np.arange(len(labs))
ax = axes[0]
ax.plot(x, r1['每笔期望%'], 'o-', color=BLUE, lw=2, ms=7, label='1%风险，不限仓位')
ax.plot(x, r2['每笔期望%'], 's-', color=ORANGE, lw=2, ms=6, label='1%风险，仓位≤25%')
ax.plot(x, r3['每笔期望%'], '^-', color=GREEN, lw=2, ms=6, label='0.5%风险，仓位≤25%')
ax.axhline(0, color='k', lw=.8)
ax.set_xticks(x); ax.set_xticklabels(labs); ax.set_xlabel('止损宽度')
ax.set_ylabel('每笔期望账户收益 %'); ax.legend(fontsize=9); ax.grid(alpha=.3)
ax.set_title('(a) 期望收益：窄止损靠重仓换来的', fontsize=12.5, fontweight='bold')

ax = axes[1]
ax.plot(x, r1['单笔最惨%'], 'o-', color=RED, lw=2, ms=7, label='1%风险，不限仓位')
ax.plot(x, r2['单笔最惨%'], 's-', color=ORANGE, lw=2, ms=6, label='1%风险，仓位≤25%')
ax.plot(x, r3['单笔最惨%'], '^-', color=GREEN, lw=2, ms=6, label='0.5%风险，仓位≤25%')
ax.axhline(-1, color='k', ls='--', lw=1, alpha=.6)
ax.set_xticks(x); ax.set_xticklabels(labs); ax.set_xlabel('止损宽度')
ax.set_ylabel('单笔最惨账户亏损 %'); ax.legend(fontsize=9); ax.grid(alpha=.3)
ax.set_title('(b) 尾部风险：加仓位上限后全部收敛到 -2% 内', fontsize=12.5, fontweight='bold')
fig.suptitle('三个方案：不加上限的窄止损是最差的选择', fontsize=14.5, fontweight='bold', y=1.02)
fig.tight_layout(); fig.savefig(os.path.join(FIGS, 'fig16_plan_compare.png'), dpi=140, bbox_inches='tight'); plt.close(fig)

print('\n=== 三方案对比（按宽度）===')
pv = tab.pivot_table(index='宽度', columns='方案', values=['每笔期望%', '单笔最惨%'])
print(pv.round(2).to_string())
print('\n图 -> fig13_streak / fig14_position_cap / fig15_shock / fig16_plan_compare')
