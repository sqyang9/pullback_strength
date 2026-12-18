# -*- coding: utf-8 -*-
"""
d33_rebreak_open.py — 若对"止损后再突破"开放入场（放宽/豁免组合筛子），对最佳策略有无帮助？

对比基线（596 笔，+0.942R，trail15%）：
  V0 现状      ：再突破须过完整筛子（4 笔，已含在基线里）
  V1 完全豁免  ：止损后 120 日内同票任何 T0 事件都允许入场（49 笔）
  V2 温和放宽  ：宽度 3-8% 且 箱体<28%
  V3 中度放宽  ：宽度 3-6.5% 且 箱体<25%
每个变体给出增量 R（并入基线后每信号期望变化）+ 三段检验 + 与基线持仓重叠检查。
"""
import os
import numpy as np
import pandas as pd

ROOT = r'E:\00_programing\A股数据\research\pullback_strength'
OUT = os.path.join(ROOT, '05_breakout_setup')
H = 60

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


D0 = pd.to_datetime(ev['d0'])
D1 = pd.to_datetime(ev['d1'])

# ---------- 基线 ----------
mask_base = ((W >= .03) & (W < .05) & (W / ATRP >= 1.2) & (BOX < .22)
             & np.isfinite(ATRP) & np.isfinite(BOX))
base_idx = np.flatnonzero(mask_base)
base_R = np.array([run(k)[0] for k in base_idx])
ok = np.isfinite(base_R)
base_idx, base_R = base_idx[ok], base_R[ok]
base_stopped = base_R <= -0.999
print(f'基线 {len(base_idx)} 笔 期望 {base_R.mean():+.3f}R 止损 {int(base_stopped.sum())} 笔')

# 组合信号集合（sym, exit日）
b_exit = {}
for k, r_, hd in zip(base_idx, base_R, [run(k)[1] for k in base_idx]):
    b_exit[k] = (str(ev.loc[k, 'sym']), D1.iloc[k] + pd.Timedelta(days=int(hd)), r_)

# ---------- 再突破事件集合（任意T0，前一笔基线信号止损后120日内） ----------
re_idx = []
for k in range(len(ev)):
    sym = str(ev.loc[k, 'sym'])
    d0 = D0.iloc[k]
    if k in base_idx:
        continue                      # 已在基线内
    # 找同票最近一笔基线信号，其止损出场在 d0 之前 0~120 天
    best = None
    for kb, (syms, exd, r_) in b_exit.items():
        if syms != sym or not (r_ <= -0.999):
            continue
        gap = (d0 - exd).days
        if 0 <= gap <= 120 and (best is None or gap < best[1]):
            best = (kb, gap)
    if best is not None:
        re_idx.append((k, best[1]))
print(f'止损后120日内同票再突破(任意T0、不含已在基线): {len(re_idx)} 笔')

rows = []
for k, gap in re_idx:
    r_, hd, rs = run(k)
    rows.append({'k': k, 'gap': gap, 'R': r_, 'hold': hd, 'width': W[k],
                 'box': BOX[k], 'atr': ATRP[k], 'year': YR[k],
                 'sym': str(ev.loc[k, 'sym']), 'd0': str(ev.loc[k, 'd0'])})
RB = pd.DataFrame(rows).dropna(subset=['R']).reset_index(drop=True)
print(f'可模拟 {len(RB)} 笔')


def seg(s):
    y = s['year'].astype(float)
    a = s.loc[y <= 2018, 'R']; b = s.loc[(y >= 2019) & (y <= 2023), 'R']
    c = s.loc[y >= 2024, 'R']
    f = lambda x: f'{x.mean():+.2f}(n={len(x)})' if len(x) else '—'
    return f(a), f(b), f(c)


print('\n===== 再突破事件整体（完全豁免筛子）=====')
print(f"n={len(RB)} 期望{RB['R'].mean():+.3f}R 中位{RB['R'].median():+.2f} "
      f"胜率{(RB['R'] > 0).mean()*100:.0f}%")
s1, s2, s3 = seg(RB)
print(f'三段 09-18 {s1} | 19-23 {s2} | 24-26 {s3}')

print('\n===== 各放宽档位 =====')
variants = {
    'V0 现状(过完整筛子)': (RB['width'] >= .03) & (RB['width'] < .05) & (RB['width'] / RB['atr'] >= 1.2) & (RB['box'] < .22),
    'V2 宽3-8% 箱<28%':   (RB['width'] >= .03) & (RB['width'] < .08) & (RB['box'] < .28),
    'V3 宽3-6.5% 箱<25%': (RB['width'] >= .03) & (RB['width'] < .065) & (RB['box'] < .25),
    'V1 完全豁免':        pd.Series(True, index=RB.index),
}
for nm, m in variants.items():
    s = RB[m]
    if len(s) == 0:
        print(f'{nm}: 0 笔'); continue
    # 并入基线后的每信号期望（按信号数平均：基线596个信号 + 新增）
    merged = np.concatenate([base_R, s['R'].to_numpy()])
    print(f"{nm}: n={len(s):3d} 期望{s['R'].mean():+.3f}R 中位{s['R'].median():+.2f} "
          f"胜率{(s['R'] > 0).mean()*100:3.0f}%  并入后总期望 {merged.mean():+.3f}R"
          f"（基线 {base_R.mean():+.3f}，Δ{(merged.mean()-base_R.mean()):+.3f}）")
    a, b, c = seg(s)
    print(f'    三段 09-18 {a} | 19-23 {b} | 24-26 {c}')

# 极端值依赖
for nm, m in variants.items():
    if nm == 'V1 完全豁免':
        a = np.sort(RB['R'].to_numpy())[::-1]
        print(f"\n豁免档 Top5 R: {np.round(a[:5], 2)}  剔Top2后期望 "
              f"{(RB['R'].sum()-a[:2].sum())/(len(RB)-2):+.3f}R")

# 持仓重叠检查：豁免档再突破的持有期与同票基线信号是否重叠
overlaps = 0
for _, s_ in RB.iterrows():
    k = int(s_['k'])
    d0k, d1k = D0.iloc[k], D1.iloc[k]
    holdk = s_['hold']
    endk = d1k + pd.Timedelta(days=int(holdk))
    for kb, (syms, exd, r_) in b_exit.items():
        if syms != s_['sym']:
            continue
        d1b = D1.iloc[kb]
        holdb = run(kb)[1]
        endb = d1b + pd.Timedelta(days=int(holdb))
        if d1k <= endb and d1b <= endk:
            overlaps += 1
            break
print(f'\n豁免档与基线同票持仓时间重叠: {overlaps}/{len(RB)}')

RB.to_parquet(os.path.join(OUT, 'rebreak_open.parquet'))
print('saved rebreak_open.parquet')
