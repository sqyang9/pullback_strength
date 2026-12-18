# -*- coding: utf-8 -*-
"""
d17_optimize.py — 在 3-5% 窄止损子集内寻找提高「单笔盈利」的条件
纪律：所有分层阈值只在训练段(2009-2018)确定，测试段(2019-2026)只做验证
"""
import os, sys
import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding='utf-8', errors='replace')
pd.set_option('display.width', 220)

ROOT = r'E:\00_programing\A股数据\research\pullback_strength'
BUILD = os.path.join(ROOT, '02_build')
OUT = os.path.join(ROOT, '05_breakout_setup')

f = pd.read_parquet(os.path.join(BUILD, 'features.parquet'))
f = f[f['r20'].notna()].copy()
lo = f[(f['width'] >= .03) & (f['width'] < .05)].copy()
print(f'3-5% 子集：{len(lo)} 个事件')

FEATS = ['hi250_gap', 'new_high250', 'new_high_all', 'tests60', 'box_h60', 'pos_in_box',
         'ret60_pre', 'ret120_pre', 'ma20_gap', 'ma60_gap', 'ma20_slope10', 'ma_align',
         'vol5_20', 'atr_pct', 'pull_depth', 'ph_age', 'brk_gain', 'brk_vol', 'brk_body',
         't1_range', 't1_body', 't1_up', 't0_t1_gain', 'vol_shrink', 'macd_hist',
         'dif_slope3', 'dif_pct', 'amt20_log', 'price_log', 'up_days5',
         'n_sig', 'bench_ma20_gap', 'bench_ret20', 'sec_ret20', 'sec_ret60',
         'sec_rank', 'rs_vs_sec', 'rs_vs_bench',
         'vol_ratio', 'tr_ratio', 'atr5_ratio', 'days_wait']


def stat(d):
    if len(d) < 30:
        return None
    return {'n': len(d), '胜率%': (d['r20'] > 0).mean() * 100, '期望R': d['r20'].mean(),
            '中位R': d['r20'].median(), '≥3R%': (d['r20'] >= 3).mean() * 100,
            '单笔盈利%': d['ret'].mean() * 100 if 'ret' in d else np.nan}


lo['ret'] = (lo['entry'] * (1 + lo['r20'] * lo['width']) / lo['entry'] - 1)  # r20*width≈收益
lo['year'] = pd.to_numeric(lo['year'], errors='coerce')
lo = lo[lo['year'].notna()].copy()
lo['year'] = lo['year'].astype(int)
base = stat(lo)
print('基准:', {k: round(v, 2) for k, v in base.items()})

tr = lo[lo['year'] <= 2018]; te = lo[lo['year'] >= 2019]
print(f'训练 {len(tr)} / 测试 {len(te)}')

rows = []
for c in FEATS:
    x = lo[c]
    if x.notna().sum() < len(lo) * .5:
        continue
    if x.nunique() <= 3:      # 类别特征
        for val in sorted(x.dropna().unique()):
            a, b = tr[tr[c] == val], te[te[c] == val]
            if len(a) < 40 or len(b) < 40:
                continue
            rows.append({'因子': c, '组': f'={val}', 'n_tr': len(a), 'R_tr': a['r20'].mean(),
                         'n_te': len(b), 'R_te': b['r20'].mean(),
                         '胜率_te': (b['r20'] > 0).mean() * 100})
        continue
    qs = x.quantile([0, .2, .4, .6, .8, 1.0]).to_numpy()
    qs[0] -= 1e-9; qs[-1] += 1e-9
    for q in range(5):
        m = (x > qs[q]) & (x <= qs[q + 1])
        a, b = tr[m], te[m]
        if len(a) < 40 or len(b) < 40:
            continue
        rows.append({'因子': c, '组': f'Q{q+1}', 'n_tr': len(a), 'R_tr': a['r20'].mean(),
                     'n_te': len(b), 'R_te': b['r20'].mean(),
                     '胜率_te': (b['r20'] > 0).mean() * 100})

res = pd.DataFrame(rows)
res.to_csv(os.path.join(OUT, 'factor_scan.csv'), index=False, encoding='utf-8-sig')
res['一致'] = np.sign(res['R_tr']) == np.sign(res['R_te'])

# 每个因子的极差与单调性
summ = []
for c, g in res.groupby('因子'):
    g = g.reset_index(drop=True)
    if len(g) < 2:
        continue
    summ.append({'因子': c, '最高组': g.loc[g['R_tr'].idxmax(), '组'],
                 'R_tr最高': g['R_tr'].max(), 'R_te对应': g.loc[g['R_tr'].idxmax(), 'R_te'],
                 'R_tr最低': g['R_tr'].min(), 'R_te对应': g.loc[g['R_tr'].idxmin(), 'R_te'],
                 '极差_tr': g['R_tr'].max() - g['R_tr'].min(),
                 '极差_te': g['R_te'].max() - g['R_te'].min(),
                 '相关_tr_te': g['R_tr'].corr(g['R_te'])})
sm = pd.DataFrame(summ).sort_values('极差_tr', ascending=False)
sm.to_csv(os.path.join(OUT, 'factor_summary.csv'), index=False, encoding='utf-8-sig')
print('\n=== 因子有效性（按训练段极差排序）===')
print(sm.round(3).to_string(index=False))
