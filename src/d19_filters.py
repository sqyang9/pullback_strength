# -*- coding: utf-8 -*-
"""d19_filters.py — 3-5% 窄止损下的二元条件检验（训练段/测试段同向才算有效）"""
import os, sys
import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding='utf-8', errors='replace')
pd.set_option('display.width', 240)
ROOT = r'E:\00_programing\A股数据\research\pullback_strength'
f = pd.read_parquet(os.path.join(ROOT, '02_build', 'features.parquet'))
f = f[f['r20'].notna()].copy()
f['year'] = pd.to_numeric(f['year'], errors='coerce')
f = f[f['year'].notna()]; f['year'] = f['year'].astype(int)
lo = f[(f['width'] >= .03) & (f['width'] < .05)].copy()

CONDS = {
    '创250日新高':            lambda d: d['new_high250'] == 1,
    '创历史新高':             lambda d: d['new_high_all'] == 1,
    '突破日超250高<2%(贴顶)': lambda d: d['hi250_gap'].between(-.02, 0),
    '距250日高还有>10%':      lambda d: d['hi250_gap'] > .10,
    '60日箱体窄(<25%)':       lambda d: d['box_h60'] < .25,
    '60日箱体宽(>45%)':       lambda d: d['box_h60'] > .45,
    '多头排列(MA5>10>20)':    lambda d: d['ma_align'] == 1,
    '站上MA60':               lambda d: d['ma60_gap'] > 0,
    'MA20上行(10日>2%)':      lambda d: d['ma20_slope10'] > .02,
    'MACD多头(DIF>DEA)':      lambda d: d['macd_hist'] > 0,
    'MACD零轴上(DIF>0)':      lambda d: d['dif_pct'] > 0,
    'MACD红柱放大':           lambda d: d['macd_hist'] > 0,
    '极度缩量(<0.5×均量)':     lambda d: d['vol_ratio'] < .50,
    '缩量(0.5-0.6)':          lambda d: d['vol_ratio'].between(.50, .60),
    '波动压缩(ATR5/ATR20<0.78)': lambda d: d['atr5_ratio'] < .78,
    'T1窄幅(<3%)':            lambda d: d['t1_range'] < .03,
    'T1阳线':                 lambda d: d['t1_up'] == 1,
    '快速回踩(≤10日)':         lambda d: d['days_wait'] <= 10,
    '慢速回踩(>18日)':         lambda d: d['days_wait'] > 18,
    '回踩贴前高(<1%)':         lambda d: d['pull_depth'] < .01,
    '回踩深(2-4%)':            lambda d: d['pull_depth'].between(.02, .04),
    '前高较新(≤10日)':         lambda d: d['ph_age'] <= 10,
    '前高较老(>25日)':         lambda d: d['ph_age'] > 25,
    '突破幅度小(<2%)':         lambda d: d['brk_gain'] < .02,
    '突破日大阳(>5%)':         lambda d: d['brk_body'] > .05,
    '突破日放量(>2×)':         lambda d: d['brk_vol'] > 2.0,
    '入场距突破点<5%':         lambda d: d['t0_t1_gain'] < .05,
    '高波动(ATR%>3.5%)':      lambda d: d['atr_pct'] > .035,
    '低价股(<10元)':           lambda d: d['price_log'] < 1,
    '高流动性(>3亿)':          lambda d: d['amt20_log'] > np.log10(3e8),
    '当日共振(≥20只)':         lambda d: d['n_sig'] >= 20,
    '大盘在MA20上':            lambda d: d['bench_ma20_gap'] > 0,
    '板块强(前20%)':           lambda d: d['sec_rank'] > .80,
    '板块弱(后20%)':           lambda d: d['sec_rank'] < .20,
    '个股强于板块10%':          lambda d: d['rs_vs_sec'] > .10,
}

tr = lo[lo['year'] <= 2018]; te = lo[lo['year'] >= 2019]


def st(d):
    a = d['r20']
    return len(d), (a > 0).mean() * 100, a.mean(), (a >= 3).mean() * 100


b_tr = st(tr); b_te = st(te)
rows = []
for name, fn in CONDS.items():
    a, b = tr[fn(tr)], te[fn(te)]
    if len(a) < 40 or len(b) < 40:
        continue
    na, wa, ra, ga = st(a); nb, wb, rb, gb = st(b)
    rows.append({'条件': name, 'n_训练': na, 'R_训练': ra, '胜率_训练': wa, '≥3R_训练': ga,
                 'n_测试': nb, 'R_测试': rb, '胜率_测试': wb, '≥3R_测试': gb,
                 '增益_训练': ra - b_tr[2], '增益_测试': rb - b_te[2],
                 '同向为正': (ra - b_tr[2] > 0) and (rb - b_te[2] > 0)})
res = pd.DataFrame(rows).sort_values('增益_测试', ascending=False)
res.to_csv(os.path.join(ROOT, '05_breakout_setup', 'binary_filters.csv'), index=False, encoding='utf-8-sig')
print(f'基准 训练 n={b_tr[0]} R={b_tr[2]:.3f} | 测试 n={b_te[0]} R={b_te[2]:.3f}\n')
print(res.round(3).to_string(index=False))
