# -*- coding: utf-8 -*-
"""d31_merge.py — 修复（二次入场）并入最佳策略组合的合并检验

问题：第十六章的二次入场（修复2-5日+缩量，止损前高-1ATR，trail20%）
      并入最佳策略（3-5% + ≥1.2ATR + 箱体<22% + trail15%）后，整体怎么样？

口径：
  A. 首次入场：最佳组合过滤 + trail15%，逐笔算 R1；R1<=-0.999 视为"初始止损"（出场价=前高）
  B. 二次入场：仅限"组合内首笔被初始止损"的事件，查 reentry_final（修复2-5日+缩量）
     的 (sym,d1)，出场用 reentry_trail_grid 的 trail=0.20
  C. 三个口径：
     - 每信号(episode)：R_ep = R1 + (R2 若触发修复入场 else 0) —— 含"没等到修复"的止损
     - 每笔执行：全部首笔 + 触发的二次入场合并统计
     - 增量：ΔR = 触发率 × E[R2]
输出：merge_summary.csv, figs/fig31_merge.png, 控制台报表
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
    ['sym', 'd1', 'atr_pct', 'box_h60']]
ev = ev.merge(fe, on=['sym', 'd1'], how='left')

E = ev['entry'].to_numpy(float)
P = ev['pivot'].to_numpy(float)
W = ev['width'].to_numpy(float)
YR = pd.to_numeric(ev['year'], errors='coerce').to_numpy()
ATRP = ev['atr_pct'].to_numpy(float)
BOX = ev['box_h60'].to_numpy(float)
N = len(ev)

FL = ev[[f'fl{h}' for h in range(1, H + 1)]].to_numpy(float)
FC = ev[[f'fc{h}' for h in range(1, H + 1)]].to_numpy(float)
FO = ev[[f'fo{h}' for h in range(1, H + 1)]].to_numpy(float)

# ---------- 1. 首次入场：最佳组合 ----------
mask = ((W >= .03) & (W < .05) & (W / ATRP >= 1.2) & (BOX < .22)
        & np.isfinite(ATRP) & np.isfinite(BOX))
idx = np.flatnonzero(mask)
print(f'全事件 {N}，最佳组合信号 {len(idx)} 笔（约 {len(idx)/18:.0f} 笔/年）')


def run(k, trail, hold=H):
    """与 d22 完全一致的因果移动止盈模拟"""
    e, p = E[k], P[k]
    rs = e - p
    if not (rs > 0):
        return np.nan, 0, 'bad'
    fl, fc, fo = FL[k], FC[k], FO[k]
    stop, hw = p, e
    for h in range(hold):
        cl = fc[h]
        if cl != cl:
            break
        lo = fl[h]
        if lo == lo and lo < stop:
            op = fo[h]
            px = op if (op == op and op < stop) else stop
            return (px - e) / rs, h + 1, 'trail'
        if cl > hw:
            hw = cl
        c = hw * (1 - trail)
        if c > stop:
            stop = c
    j = hold - 1
    while j >= 0 and fc[j] != fc[j]:
        j -= 1
    if j < 0:
        return np.nan, 0, 'bad'
    return (fc[j] - e) / rs, j + 1, 'time'


rows = []
for k in idx:
    r, hd, rs = run(k, .15)
    rows.append({'sym': ev.loc[k, 'sym'], 'd1': str(ev.loc[k, 'd1']),
                 'year': YR[k], 'R1': r, 'hold1': hd, 'reason1': rs})
t1 = pd.DataFrame(rows).dropna(subset=['R1'])
t1['stopped'] = t1['R1'] <= -0.999          # 出场价=前高（含跳空穿损）
print(f'首笔可统计 {len(t1)}，其中初始止损 {int(t1["stopped"].sum())} '
      f'({t1["stopped"].mean()*100:.0f}%)')

# ---------- 2. 二次入场（修复2-5日+缩量，trail20%） ----------
fin = pd.read_parquet(os.path.join(OUT, 'reentry_final.parquet'))
grid = pd.read_parquet(os.path.join(OUT, 'reentry_trail_grid.parquet'))
g20 = grid[grid['trail'] == 0.20][['sym', 'd1', 'R', 'pct', 'hold', 'reason']].rename(
    columns={'R': 'R2', 'pct': 'pct2', 'hold': 'hold2', 'reason': 'reason2'})
fin2 = fin.merge(g20, on=['sym', 'd1'], how='left')
if 'R2_g' in fin2.columns:      # 万一列名冲突
    fin2['R2'] = fin2['R2_g'].fillna(fin2['R2'])
fin2['key'] = fin2['sym'].astype(str) + '|' + fin2['d1'].astype(str)
re_map = fin2.drop_duplicates('key').set_index('key')[
    ['repair_date', 'R2', 'hold2', 'reason2', 'w2', 'atr_pct']].to_dict('index')

t1['key'] = t1['sym'].astype(str) + '|' + t1['d1'].astype(str)
t1['re_hit'] = t1['key'].isin(re_map)
print(f'\n组合内初始止损 {int(t1["stopped"].sum())} 笔 → 命中修复入场 '
      f'{int((t1["stopped"] & t1["re_hit"]).sum())} 笔 '
      f'(触发率 {(t1["stopped"] & t1["re_hit"]).sum() / max(t1["stopped"].sum(), 1) * 100:.0f}%)')

# ---------- 3. 合并统计 ----------
t1['R2'] = 0.0
t1.loc[t1['stopped'] & t1['re_hit'], 'R2'] = [
    re_map[k]['R2'] for k in t1.loc[t1['stopped'] & t1['re_hit'], 'key']]
t1['R_ep'] = t1['R1'] + t1['R2']            # episode 口径
t1['exec'] = 1                              # 首笔必执行
t1.loc[t1['stopped'] & t1['re_hit'], 'exec'] = 2

YEAR0, YEAR1 = 2009, 2026
NY = YEAR1 - YEAR0 + 1


def seg(a, y):
    y = np.asarray(y, float)
    a = np.asarray(a, float)
    return (a[y <= 2018].mean() if (y <= 2018).any() else np.nan,
            a[(y >= 2019) & (y <= 2023)].mean() if ((y >= 2019) & (y <= 2023)).any() else np.nan,
            a[y >= 2024].mean() if (y >= 2024).any() else np.nan)


def winsor(a, q=.05):
    a = np.asarray(a, float)
    lo, hi = np.quantile(a, [q, 1 - q])
    return np.clip(a, lo, hi)


base_mean = t1['R1'].mean()
ep_mean = t1['R_ep'].mean()
re_rows = t1[t1['stopped'] & t1['re_hit']]
re_R = re_rows['R2'].to_numpy()
y_re = re_rows['year'].to_numpy(float)

print('\n================ 合并结果 ================')
print(f'① 仅首笔（基线）：n={len(t1)}  期望R={base_mean:.3f}  '
      f'三段 {seg(t1["R1"], t1["year"])[0]:.2f}/{seg(t1["R1"], t1["year"])[1]:.2f}/{seg(t1["R1"], t1["year"])[2]:.2f}')
print(f'② 并入修复·每信号口径：n={len(t1)}  期望R={ep_mean:.3f}  '
      f'增量 {ep_mean-base_mean:+.3f} R/信号（{(ep_mean-base_mean)*NY:+.1f} R/年）')
s1, s2, s3 = seg(t1['R_ep'], t1['year'])
print(f'   三段 {s1:.2f}/{s2:.2f}/{s3:.2f}  {"✅全正" if min(s1,s2,s3)>0 else "❌"}')
n_exec = int(t1['exec'].sum())
r_exec = np.concatenate([t1['R1'].to_numpy(), re_R])
print(f'③ 并入修复·每笔执行口径：n={n_exec}  期望R={r_exec.mean():.3f}  '
      f'约 {n_exec/NY:.0f} 笔/年')
print(f'   二次入场子样本：n={len(re_R)}  期望R={re_R.mean():.3f}  '
      f'胜率{(re_R>0).mean()*100:.0f}%  中位{np.median(re_R):.2f}  '
      f'截尾5%均值={winsor(re_R).mean():.3f}')
b1, b2, b3 = seg(re_R, y_re)
print(f'   二次三段 {b1:.2f}/{b2:.2f}/{b3:.2f}  {"✅全正" if min(b1,b2,b3)>0 else "❌"}')

# bootstrap CI（二次入场子样本 + 增量）
rng = np.random.default_rng(7)
bs = np.array([rng.choice(re_R, len(re_R)).mean() for _ in range(2000)])
print(f'   二次期望R 95%CI [{np.quantile(bs,.025):.3f}, {np.quantile(bs,.975):.3f}]')
inc_ep = t1['R_ep'].to_numpy() - t1['R1'].to_numpy()
bs2 = np.array([rng.choice(inc_ep, len(inc_ep)).mean() for _ in range(2000)])
print(f'   每信号增量 95%CI [{np.quantile(bs2,.025):.3f}, {np.quantile(bs2,.975):.3f}]')

# ---------- 4. 仓位冲突检查：修复入场日附近同票是否另有新信号 ----------
sig = ev.iloc[idx][['sym', 'd1']].copy()
sig['d1t'] = pd.to_datetime(sig['d1'].astype(str))
conflict = 0
for _, r in re_rows.iterrows():
    rd = pd.to_datetime(str(re_map[r['key']]['repair_date']))
    same = sig[(sig['sym'] == r['sym']) & (sig['d1t'] >= rd) &
               (sig['d1t'] <= rd + pd.Timedelta(days=45))]
    if len(same):
        conflict += 1
print(f'\n仓位冲突：修复入场后45日内同票又出现新组合信号 {conflict}/{len(re_rows)} 笔'
      f'（实盘只做其一即可，不重复占仓）')

# ---------- 5. 2022H2 预演回补 ----------
hy = pd.read_csv(os.path.join(OUT, 'halfyear_2022H2_trades.csv'), dtype={'sym': str})
hy['sym6'] = hy['sym'].str.zfill(6)
add = 0.0
lines = []
for _, r in hy[hy['R'] <= -0.999].iterrows():
    k = f"{r['sym6']}|"  # 半年表无 d1，用日期匹配：找该票 repair 在持仓结束后的修复
    cand = fin2[(fin2['sym'] == r['sym6'])]
    for _, c in cand.iterrows():
        rd = pd.to_datetime(str(c['repair_date']))
        if pd.to_datetime(r['dout']) < rd <= pd.to_datetime(r['dout']) + pd.Timedelta(days=40):
            add += c['R2']
            lines.append(f"   {r['sym6']} 首笔{r['R']:+.2f}R → 修复入场 {c['repair_date']} {c['R2']:+.2f}R")
            break
print(f'\n2022H2 预演回补：9 笔中 6 笔止损，其中命中修复入场 {len(lines)} 笔：')
for ln in lines:
    print(ln)
print(f'   半年总成绩 {hy["R"].sum():+.2f}R → 并入修复后 {hy["R"].sum()+add:+.2f}R（{add:+.2f}R）')

# ---------- 6. 汇总表 ----------
summary = pd.DataFrame([
    {'口径': '仅首笔（基线）', '样本': len(t1), '期望R': base_mean, '胜率%': (t1['R1'] > 0).mean() * 100,
     'R_0918': seg(t1['R1'], t1['year'])[0], 'R_1923': seg(t1['R1'], t1['year'])[1],
     'R_2426': seg(t1['R1'], t1['year'])[2]},
    {'口径': '并入修复·每信号', '样本': len(t1), '期望R': ep_mean, '胜率%': (t1['R_ep'] > 0).mean() * 100,
     'R_0918': s1, 'R_1923': s2, 'R_2426': s3},
    {'口径': '并入修复·每笔执行', '样本': n_exec, '期望R': r_exec.mean(), '胜率%': (r_exec > 0).mean() * 100,
     'R_0918': np.nan, 'R_1923': np.nan, 'R_2426': np.nan},
    {'口径': '二次入场子样本', '样本': len(re_R), '期望R': re_R.mean(), '胜率%': (re_R > 0).mean() * 100,
     'R_0918': b1, 'R_1923': b2, 'R_2426': b3},
])
summary.to_csv(os.path.join(OUT, 'merge_summary.csv'), index=False, encoding='utf-8-sig')
t1.drop(columns=['key']).to_parquet(os.path.join(OUT, 'merged_trades.parquet'), index=False)
print('\n已保存 merge_summary.csv / merged_trades.parquet')

# ---------- 7. 图 fig31 ----------
fig, axes = plt.subplots(1, 3, figsize=(17, 5.4))
ax = axes[0]
labels = ['仅首笔\n(基线)', '并入修复\n每信号', '并入修复\n每笔执行']
vals = [base_mean, ep_mean, r_exec.mean()]
cols = [GRAY, BLUE, PURPLE]
b = ax.bar(labels, vals, color=cols, width=.55)
for r_, v in zip(b, vals):
    ax.text(r_.get_x() + r_.get_width() / 2, v + .015, f'{v:.3f}R',
            ha='center', fontsize=12, fontweight='bold')
ax.axhline(0, color='k', lw=.8)
ax.set_title('期望R：修复并入前后', fontsize=13, fontweight='bold')
ax.grid(axis='y', alpha=.3)
ax.set_ylim(0, max(vals) * 1.18)
ax.annotate(f'增量 {ep_mean-base_mean:+.3f} R/信号\n≈ {(ep_mean-base_mean)*NY:+.1f} R/年',
            xy=(1, ep_mean), xytext=(1.45, ep_mean * .62), fontsize=11, color=BLUE,
            arrowprops=dict(arrowstyle='->', color=BLUE))

ax = axes[1]
x = np.arange(3)
w = .35
seg_base = seg(t1['R1'], t1['year'])
seg_ep = (s1, s2, s3)
ax.bar(x - w / 2, seg_base, w, color=GRAY, label='仅首笔')
ax.bar(x + w / 2, seg_ep, w, color=BLUE, label='并入修复')
for i, (a_, b_) in enumerate(zip(seg_base, seg_ep)):
    ax.text(i - w / 2, a_ + .01, f'{a_:.2f}', ha='center', fontsize=10)
    ax.text(i + w / 2, b_ + .01, f'{b_:.2f}', ha='center', fontsize=10)
ax.set_xticks(x)
ax.set_xticklabels(['2009-18', '2019-23', '2024-26'])
ax.axhline(0, color='k', lw=.8)
ax.set_title('三段稳健性（每信号口径）', fontsize=13, fontweight='bold')
ax.legend()
ax.grid(axis='y', alpha=.3)

ax = axes[2]
yr_inc = t1.groupby('year').apply(lambda d: d['R_ep'].sum() - d['R1'].sum()).astype(float)
yr_base = t1.groupby('year')['R1'].sum().astype(float)
colors = [RED if v < 0 else GREEN for v in yr_inc.values]  # 涨红跌绿
ax.bar(yr_inc.index, yr_inc.values, color=colors, width=.7)
ax.axhline(0, color='k', lw=.8)
ax.set_title('修复入场带来的年度增量R', fontsize=13, fontweight='bold')
ax.grid(axis='y', alpha=.3)
ax.set_xlabel('年份')

fig.suptitle('fig31  二次入场（修复2-5日+缩量·止损前高-1ATR·trail20%）并入最佳策略组合',
             fontsize=15, fontweight='bold')
fig.tight_layout(rect=(0, 0, 1, .94))
fig.savefig(os.path.join(FIG, 'fig31_merge.png'), dpi=150, bbox_inches='tight')
print('已保存 figs/fig31_merge.png')
