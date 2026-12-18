# -*- coding: utf-8 -*-
"""
d32_rebreak.py — 止损后"修复→再突破前高"是否自动回到主策略子集？

机制：d10 的 fresh breakout = 今日收盘 > 前60日最高 且 昨日收盘未站上前高。
止损后价格跌回前高下方，只要修复期内不创新高，rolling 60日max 仍是老前高 P；
再次收盘站上 P 时昨日收盘 <= P，自动构成新的 T0 —— 即"再突破"天然是主扫描的
全新事件，走同样的 T1（回踩+缩量+压缩）与最佳组合过滤，不需要任何"修复入场"特判。

本脚本做两件事：
 A. 600226 逐事件核对：2022-07-21 止损那笔与 2022-08-11 再突破那笔的属性与结果
 B. 全样本统计：596 笔组合信号中，多少笔是"同票前一笔组合信号止损后 120 日内
    的再突破"？这些再突破信号的表现 vs 其余组合信号（三段检验）
"""
import os
import numpy as np
import pandas as pd

ROOT = r'E:\00_programing\A股数据\research\pullback_strength'
OUT = os.path.join(ROOT, '05_breakout_setup')
H = 60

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

FL = ev[[f'fl{h}' for h in range(1, H + 1)]].to_numpy(float)
FC = ev[[f'fc{h}' for h in range(1, H + 1)]].to_numpy(float)
FO = ev[[f'fo{h}' for h in range(1, H + 1)]].to_numpy(float)


def run(k, trail=.15, hold=H):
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


mask = ((W >= .03) & (W < .05) & (W / ATRP >= 1.2) & (BOX < .22)
        & np.isfinite(ATRP) & np.isfinite(BOX))
idx = np.flatnonzero(mask)
print(f'全事件 {len(ev)}，最佳组合信号 {len(idx)} 笔')

rows = []
for k in idx:
    r, hd, rs = run(k)
    rows.append({'k': k, 'sym': str(ev.loc[k, 'sym']), 'd0': str(ev.loc[k, 'd0']),
                 'd1': str(ev.loc[k, 'd1']), 'year': YR[k], 'R': r, 'hold': hd,
                 'reason': rs, 'entry': E[k], 'pivot': P[k], 'width': W[k]})
T = pd.DataFrame(rows).dropna(subset=['R']).reset_index(drop=True)
T['d0'] = pd.to_datetime(T['d0'])
T['d1'] = pd.to_datetime(T['d1'])
T['stopped'] = T['R'] <= -0.999
# 止损出场日 ≈ d1 + hold（R<=-1 时 hold 即止损日序数）
T['exit_date'] = T['d1'] + pd.to_timedelta(T['hold'], unit='D')  # 近似，用于排序即可

print(f'可统计 {len(T)}，初始止损 {int(T["stopped"].sum())} 笔')

# ---------- A. 600226 逐事件 ----------
print('\n===== A. 600226 事件链 =====')
e6 = T[T['sym'] == '600226'].sort_values('d0')
for _, r_ in e6.iterrows():
    tag = ' <-- 2022H2 止损笔' if r_['d0'] == pd.Timestamp('2022-07-21') else ''
    tag2 = ' <-- 再突破笔' if r_['d0'] == pd.Timestamp('2022-08-11') else ''
    print(f"{r_['d0'].date()} 入 {r_['entry']:8.2f} 前高 {r_['pivot']:8.2f} "
          f"宽 {r_['width']*100:4.1f}%  R={r_['R']:+.2f} ({r_['reason']}, {r_['hold']}日){tag}{tag2}")

# 止损笔与再突破笔之间，价格是否先跌回前高下方（=真"修复"）？
a = e6[e6['d0'] == pd.Timestamp('2022-07-21')]
b = e6[e6['d0'] == pd.Timestamp('2022-08-11')]
if len(a) and len(b):
    print(f"\n止损笔 R={a['R'].iloc[0]:+.2f}，再突破笔 R={b['R'].iloc[0]:+.2f}"
          f" → 一次止损后同票再突破即回子集，结果{'扭回' if b['R'].iloc[0] > 0 else '仍亏'}")

# ---------- B. 全样本：止损后的再突破信号 ----------
print('\n===== B. 止损后 120 日内同票再突破的组合信号 =====')
# 对每个组合信号，查它之前同票最近一笔组合信号是否止损、且 d0 间隔 <= 120 日
T = T.sort_values(['sym', 'd0']).reset_index(drop=True)
is_re = np.zeros(len(T), bool)
gap_d = np.full(len(T), np.nan)
prev_R = np.full(len(T), np.nan)
for i in range(1, len(T)):
    if T.loc[i, 'sym'] != T.loc[i - 1, 'sym']:
        continue
    prev = T.loc[i - 1]
    gap = (T.loc[i, 'd0'] - prev['d1']).days
    if 0 <= gap and prev['stopped'] and gap <= 120:
        is_re[i] = True
        gap_d[i] = gap
        prev_R[i] = prev['R']
T['is_rebreak'] = is_re
T['gap_days'] = gap_d
T['prev_R'] = prev_R

nb = int(T['is_rebreak'].sum())
print(f'组合信号中属"前一笔止损后120日内再突破"：{nb} 笔'
      f'（占全部组合信号 {nb/len(T)*100:.1f}%，占止损笔 {nb/max(T["stopped"].sum(),1)*100:.1f}%）')

reS, otS = T[T['is_rebreak']], T[~T['is_rebreak']]


def seg(s):
    y = s['year'].astype(float)
    return (s.loc[y <= 2018, 'R'].mean(), s.loc[(y >= 2019) & (y <= 2023), 'R'].mean(),
            s.loc[y >= 2024, 'R'].mean())


for nm, s in [('再突破信号', reS), ('其余组合信号', otS), ('全部组合信号', T)]:
    s1, s2, s3 = seg(s)
    print(f"{nm:8s} n={len(s):4d} 胜率{(s['R'] > 0).mean()*100:4.1f}% 期望{s['R'].mean():+.3f}R "
          f"中位{s['R'].median():+.2f} | 三段 {s1:+.2f} / {s2:+.2f} / {s3:+.2f}")

if nb:
    print(f"\n再突破信号距前一笔止损：中位 {reS['gap_days'].median():.0f} 天"
          f"（区间 {reS['gap_days'].min():.0f}~{reS['gap_days'].max():.0f}）")
    print(f"前一笔止损票的再突破信号 R 分布：中位 {reS['R'].median():+.2f}，"
          f"均值 {reS['R'].mean():+.2f}，正收益占比 {(reS['R'] > 0).mean()*100:.0f}%")
    # 与"修复入场"对比：这些票若走修复入场是什么结果
    fin = pd.read_parquet(os.path.join(OUT, 'reentry_final.parquet'))
    rb_keys = set(zip(reS['sym'], reS['d1'].dt.strftime('%Y-%m-%d')))
    hit = sum(1 for s_, d_ in rb_keys if ((fin['sym'].astype(str) == s_) & (fin['d1'].astype(str) == d_)).any())
    print(f"其中同时触发过'修复2-5日入场'条件的：{hit}/{nb}（两条路径重叠度）")

# 年度分布
print('\n再突破信号按年：')
print(T[T['is_rebreak']].groupby(T['year']).agg(n=('R', 'size'), R=('R', 'mean')).round(2).to_string())

T.to_parquet(os.path.join(OUT, 'rebreak_trades.parquet'))
print('\nsaved rebreak_trades.parquet')
