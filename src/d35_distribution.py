# -*- coding: utf-8 -*-
"""
d35_distribution.py — 母题收口：强势板块中的强势个股，回踩后不同形态下
                       未来收益分布有没有统计优势？

维度（全部在 23,046 个"突破前高→回踩压缩"事件内部分层比较）：
  D1 强势板块   sec_rank（板块收益排名）前20% vs 后20%
  D2 相对强度   rs_vs_sec（个股20日收益−板块20日收益）前20% vs 后20%
  D3 缩量程度   vol_shrink（T1量/20日均量）低50% vs 高50%
  D4 回踩深度   pull_depth 深50% vs 浅50%
  D5 箱体宽度   box_h60 <22% vs >=22%
收益口径：r20 / r60（朴素前瞻收益，无止损）+ R15（止损+trail15%口径）
检验：均值/中位/胜率/±20%尾部 + KS统计量 + 三段一致性
"""
import os
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

ROOT = r'E:\00_programing\A股数据\research\pullback_strength'
OUT = os.path.join(ROOT, '05_breakout_setup')

ev = pd.read_parquet(os.path.join(OUT, 'setup_events_scored.parquet'))
fe = pd.read_parquet(os.path.join(ROOT, '02_build', 'features.parquet'))
df = ev.merge(fe[['sym', 'd1', 'sec_rank', 'rs_vs_sec', 'vol_shrink', 'pull_depth',
                  'box_h60', 'atr_pct']], on=['sym', 'd1'], how='left')
df['r20'] = df['r20'].astype(float)
df['r60'] = df['r60'].astype(float)
y = pd.to_numeric(df['year'], errors='coerce')


def stopR(sub, trail=.15):
    """止损+移动止盈口径的期望R（与d22一致，基于fl/fc/fo路径）"""
    cols_f = [f'fl{h}' for h in range(1, 61)]
    rs = sub['entry'].to_numpy(float) - sub['pivot'].to_numpy(float)
    FL = sub[cols_f].to_numpy(float)
    FC = sub[[f'fc{h}' for h in range(1, 61)]].to_numpy(float)
    out = np.full(len(sub), np.nan)
    for i in range(len(sub)):
        e, p = rs[i] + sub['pivot'].to_numpy(float)[i], sub['pivot'].to_numpy(float)[i]
        if not (rs[i] > 0):
            continue
        stop, hw, ok = p, e, False
        for h in range(60):
            cl = FC[i, h]
            if cl != cl:
                break
            lo = FL[i, h]
            if lo == lo and lo < stop:
                out[i] = (min(stop, max(FL[i, h], stop)) - e) / rs[i] if False else (stop - e) / rs[i]
                ok = True
                break
            if cl > hw:
                hw = cl
            c = hw * (1 - trail)
            if c > stop:
                stop = c
        if not ok:
            j = 59
            while j >= 0 and FC[i, j] != FC[i, j]:
                j -= 1
            if j >= 0:
                out[i] = (FC[i, j] - e) / rs[i]
    return out


DIMS = {
    'D1 强势板块(sec_rank前20%)': df['sec_rank'] <= .2,
    'D1 弱势板块(sec_rank后20%)': df['sec_rank'] >= .8,
    'D2 相对强度强(rs前20%)':     df['rs_vs_sec'] >= df['rs_vs_sec'].quantile(.8),
    'D2 相对强度弱(rs后20%)':     df['rs_vs_sec'] <= df['rs_vs_sec'].quantile(.2),
    'D3 缩量深(低50%)':           df['vol_shrink'] <= df['vol_shrink'].median(),
    'D3 缩量浅(高50%)':           df['vol_shrink'] > df['vol_shrink'].median(),
    'D4 回踩深(接近前高,低50%)':   df['pull_depth'] <= df['pull_depth'].median(),
    'D4 回踩浅(远在前高上方,高50%)': df['pull_depth'] > df['pull_depth'].median(),
    'D5 箱体窄<22%':              df['box_h60'] < .22,
    'D5 箱体宽>=22%':             df['box_h60'] >= .22,
}

print('===== 各分层未来收益分布（事件级，n=23046）=====')
print(f"{'分层':<26}{'n':>6}{'r20均值':>9}{'r60均值':>9}{'r60中位':>9}{'r60胜率':>8}"
      f"{'>+20%':>7}{'<-20%':>7}{'KS(vs补集)':>11}{'三段r60':>22}")
rows = []
for name, m in DIMS.items():
    s = df[m]
    comp = df[~m]
    ks = ks_2samp(s['r60'].dropna(), comp['r60'].dropna())
    y1 = y[m]
    seg = [s.loc[y1 <= 2018, 'r60'].mean(), s.loc[(y1 >= 2019) & (y1 <= 2023), 'r60'].mean(),
           s.loc[y1 >= 2024, 'r60'].mean()]
    segs = '/'.join(f'{v:+.3f}' if v == v else '—' for v in seg)
    print(f"{name:<26}{len(s):>6}{s['r20'].mean():>9.3f}{s['r60'].mean():>9.3f}"
          f"{s['r60'].median():>9.3f}{(s['r60'] > 0).mean()*100:>7.1f}%"
          f"{(s['r60'] > .2).mean()*100:>6.1f}%{(s['r60'] < -.2).mean()*100:>6.1f}%"
          f"{ks.statistic:>8.3f}(p={ks.pvalue:.2f}){segs:>22}")
    rows.append({'分层': name, 'n': len(s), 'r20均值': s['r20'].mean(), 'r60均值': s['r60'].mean(),
                 'r60中位': s['r60'].median(), 'r60胜率': (s['r60'] > 0).mean(),
                 'p20': (s['r60'] > .2).mean(), 'n20': (s['r60'] < -.2).mean(),
                 'KS': ks.statistic, 'KS_p': ks.pvalue,
                 'seg1': seg[0], 'seg2': seg[1], 'seg3': seg[2]})

pd.DataFrame(rows).to_csv(os.path.join(OUT, 'distribution_answer.csv'),
                          index=False, encoding='utf-8-sig')

# 三段交互：强势板块×窄箱体 的联合是否稳健（这是对母题最正面的组合）
print('\n===== 联合分层：板块×形态 =====')
for lab, m in [
    ('强板块&窄箱体', (df['sec_rank'] <= .2) & (df['box_h60'] < .22)),
    ('弱板块&宽箱体', (df['sec_rank'] >= .8) & (df['box_h60'] >= .22)),
    ('强板块&宽箱体', (df['sec_rank'] <= .2) & (df['box_h60'] >= .22)),
    ('弱板块&窄箱体', (df['sec_rank'] >= .8) & (df['box_h60'] < .22)),
]:
    s = df[m]
    seg = [s.loc[y[m] <= 2018, 'r60'].mean(), s.loc[(y[m] >= 2019) & (y[m] <= 2023), 'r60'].mean(),
           s.loc[y[m] >= 2024, 'r60'].mean()]
    segs = '/'.join(f'{v:+.3f}' for v in seg)
    print(f"{lab:<14} n={len(s):>5}  r60均值{s['r60'].mean():+.4f}  中位{s['r60'].median():+.4f}  三段 {segs}")
print('\nsaved distribution_answer.csv')
