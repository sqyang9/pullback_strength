# -*- coding: utf-8 -*-
"""
d41_stop_vs_ma.py — 真正的"悬空止损"变量：止损位相对 MA20 的位置

d38 测的是"入场价距 MA20"（ma20_gap），结论是收窄反而伤右尾。
但用户观察的机制更精确：**止损位（前高 P）落在 MA20 附近或上方时，
价格回踩 MA20 的自然波动必然触发止损** —— 这是 stop_vs_ma20，不是 ma20_gap。

定义（T1 时点全部可知，无未来函数）：
    ma20_gap  g = 入场价/MA20 - 1
    width     w = (入场价 - P)/入场价
    stop_vs_ma20 = P/MA20 - 1 = (1+g)(1-w) - 1
      > 0 → 止损位在 MA20 上方：价格回踩到 MA20 时已跌破止损，必被打损
      < 0 → 止损位在 MA20 下方：MA20 是安全垫

检验：分层表现 + 剔除危险区的阈值梯度 + 三段一致性 + 账户口径 + 与 ATR 条件的交互
"""
import os
import numpy as np
import pandas as pd

ROOT = r'E:\00_programing\A股数据\research\pullback_strength'
OUT = os.path.join(ROOT, '05_breakout_setup')
H, TRAIL = 60, .15

ev = pd.read_parquet(os.path.join(OUT, 'setup_events_scored.parquet')).reset_index(drop=True)
fe = pd.read_parquet(os.path.join(ROOT, '02_build', 'features.parquet'))[
    ['sym', 'd1', 'atr_pct', 'box_h60', 'ma20_gap', 'ma60_gap', 'vol_shrink']]
ev = ev.merge(fe, on=['sym', 'd1'], how='left')

E = ev['entry'].to_numpy(float)
P = ev['pivot'].to_numpy(float)
W = ev['width'].to_numpy(float)
ATRP = ev['atr_pct'].to_numpy(float)
BOX = ev['box_h60'].to_numpy(float)
G = ev['ma20_gap'].to_numpy(float)
FL = ev[[f'fl{h}' for h in range(1, H + 1)]].to_numpy(float)
FC = ev[[f'fc{h}' for h in range(1, H + 1)]].to_numpy(float)
FO = ev[[f'fo{h}' for h in range(1, H + 1)]].to_numpy(float)
Y = pd.to_datetime(ev['d1']).dt.year.to_numpy()


def run(k, trail=TRAIL):
    e, p = E[k], P[k]
    rs = e - p
    if rs <= 0:
        return np.nan
    fl, fc, fo = FL[k], FC[k], FO[k]
    stop, hw = p, e
    for h in range(H):
        if fc[h] != fc[h]:
            break
        if fl[h] == fl[h] and fl[h] < stop:
            op = fo[h]
            px = op if (op == op and op < stop) else stop
            return (px - e) / rs
        if fc[h] > hw:
            hw = fc[h]
        c = hw * (1 - trail)
        if c > stop:
            stop = c
    j = H - 1
    while j >= 0 and fc[j] != fc[j]:
        j -= 1
    return (fc[j] - e) / rs if j >= 0 else np.nan


mask = ((W >= .03) & (W < .05) & (W / ATRP >= 1.2) & (BOX < .22)
        & np.isfinite(ATRP) & np.isfinite(BOX))
idx = np.flatnonzero(mask)
R = np.array([run(k) for k in idx])
SV = (1 + G[idx]) * (1 - W[idx]) - 1
ok = np.isfinite(R) & np.isfinite(SV)
R, SV = R[ok], SV[ok]
y, w, g = Y[idx][ok], W[idx][ok], G[idx][ok]
n = len(R)
print(f'组合样本 n={n} 期望 {R.mean():+.3f}R 中位 {np.median(R):+.2f} '
      f'胜率 {(R > 0).mean() * 100:.1f}% 止损率 {(R <= -.999).mean() * 100:.0f}%')


def seg(v, yy):
    return (v[yy <= 2018].mean(), v[(yy >= 2019) & (yy <= 2023)].mean(), v[yy >= 2024].mean())


def acct(R, w):
    return (np.minimum(.01, .25 * np.asarray(w)) * np.asarray(R)).mean() * 100


s1, s2, s3 = seg(R, y)
print(f'三段 {s1:+.2f} / {s2:+.2f} / {s3:+.2f}   账户 {acct(R, w):+.3f}%/笔')

# ---------- 1. 分层 ----------
print('\n=== 1. 按 stop_vs_ma20 分层 ===')
print(f"{'区间':16s}{'n':>5s}{'占比':>7s}{'期望R':>8s}{'中位':>7s}{'胜率':>7s}{'止损率':>7s}{'账户%':>8s}  三段")
bands = [(-9, -.04, 'MA20下方>4%'), (-.04, -.02, '下方2-4%'), (-.02, -.01, '下方1-2%'),
         (-.01, 0, '下方0-1%'), (0, .01, '上方0-1%'), (.01, .02, '上方1-2%'), (.02, 9, '上方>2%')]
for lo, hi, lab in bands:
    q = (SV > lo) & (SV <= hi)
    if q.sum() < 5:
        continue
    a, b, c = seg(R[q], y[q])
    print(f'{lab:16s}{q.sum():5d}{q.sum()/n*100:6.0f}%{R[q].mean():+8.3f}{np.median(R[q]):+7.2f}'
          f'{(R[q]>0).mean()*100:6.1f}%{(R[q]<=-.999).mean()*100:6.0f}%{acct(R[q],w[q]):+8.3f}  '
          f'{a:+.2f}/{b:+.2f}/{c:+.2f}')

print('\n危险区（止损位在 MA20 上方）合计：')
q = SV > 0
print(f'  n={q.sum()} ({q.sum()/n*100:.0f}%)  期望{R[q].mean():+.3f}  止损率{(R[q]<=-.999).mean()*100:.0f}%'
      f'  安全区 n={(~q).sum()} 期望{R[~q].mean():+.3f}')
d = R[q].mean() - R[~q].mean()
se = np.sqrt(R[q].var() / q.sum() + R[~q].var() / (~q).sum())
print(f'  差值 {d:+.3f}R  t={d/se:.2f}')

# ---------- 2. 剔除危险区的阈值梯度 ----------
print('\n=== 2. 剔除"止损位在 MA20 上方 [-lo, +hi]"的阈值梯度 ===')
rows = []
for lo in [-.01, -.005, 0]:
    for hi in [.005, .01, .015, .02, .03]:
        keep = ~((SV > lo) & (SV <= hi))
        a, b, c = seg(R[keep], y[keep])
        rows.append({'lo': lo, 'hi': hi, 'n': int(keep.sum()), 'R': R[keep].mean(),
                     'stop%': (R[keep] <= -.999).mean() * 100, 'acct': acct(R[keep], w[keep]),
                     's1': a, 's2': b, 's3': c})
        print(f'  剔除({lo*100:+.1f}%,{hi*100:+.1f}%] n={keep.sum():3d} 期望{R[keep].mean():+.3f} '
              f'止损{(R[keep]<=-.999).mean()*100:3.0f}% 账户{acct(R[keep],w[keep]):+.3f}  '
              f'三段 {a:+.2f}/{b:+.2f}/{c:+.2f}')
GR = pd.DataFrame(rows)

# ---------- 3. 与 ATR 条件交互 ----------
print('\n=== 3. 与既有过滤条的交互（是否重复）===')
ratio = (W / ATRP)[idx][ok]
print(f'  stop_vs_ma20 与 width 相关 {np.corrcoef(SV, w)[0,1]:+.2f}，'
      f'与 width/ATR 相关 {np.corrcoef(SV, ratio)[0,1]:+.2f}，'
      f'与 ma20_gap 相关 {np.corrcoef(SV, g)[0,1]:+.2f}')
base = R
comb = R[SV <= 0]
print(f'  仅剔危险区                n={len(comb):3d} 期望{comb.mean():+.3f}')
print(f'  基准（含危险区）           n={len(base):3d} 期望{base.mean():+.3f}')

# 危险区在 ATR 高低两档内的分布
hi_atr = ratio >= np.median(ratio)
for lab, m_ in [('ATR比高50%', hi_atr), ('ATR比低50%', ~hi_atr)]:
    s = (SV > 0) & m_
    print(f'  {lab}: 危险区占比 {s.sum()/m_.sum()*100:.0f}%  危险区期望 {R[s].mean() if s.sum() else np.nan:+.3f}')

# ---------- 4. 保存 ----------
GR.to_csv(os.path.join(OUT, 'stop_vs_ma20_ladder.csv'), index=False, encoding='utf-8-sig')
pd.DataFrame({'k': idx[ok], 'sym': ev['sym'].to_numpy()[idx][ok], 'd1': ev['d1'].to_numpy()[idx][ok],
              'R': R, 'stop_vs_ma20': SV, 'ma20_gap': g, 'width': w,
              'year': y}).to_parquet(os.path.join(OUT, 'stop_vs_ma20.parquet'))
print('\n保存完成')
