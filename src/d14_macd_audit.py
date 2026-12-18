# -*- coding: utf-8 -*-
"""
d14_macd_audit.py
1) 未来函数审计：截断检验——只用T1及以前的数据重算信号，验证与全样本结果一致
2) MACD 水上/多头 过滤的增量效果
3) 最佳设置网格（止损×MACD×宽度×持仓期），按金额期望排序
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

ROOT = r'E:\00_programing\A股数据\research\pullback_strength'
OUT  = os.path.join(ROOT, '05_breakout_setup')
FIGS = os.path.join(OUT, 'figs')
DATA = os.path.join(ROOT, '01_data', 'stock_hfq')
RED, GREEN, BLUE = '#d64545', '#2e9e6b', '#3b6fd4'
H = 60

ev = pd.read_parquet(os.path.join(OUT, 'setup_events_scored.parquet'))
N = len(ev)
fl = ev[[f'fl{h}' for h in range(1, H+1)]].to_numpy()
fc = ev[[f'fc{h}' for h in range(1, H+1)]].to_numpy()
fo = ev[[f'fo{h}' for h in range(1, H+1)]].to_numpy()
E = ev['entry'].to_numpy(); P = ev['pivot'].to_numpy()

# ================= 1. 未来函数截断审计 =================
print('=' * 60)
print('一、未来函数审计（截断检验：仅用T1及以前数据重算信号）')
rng = np.random.default_rng(42)
samp = ev.sample(min(300, N), random_state=42)
ok_pivot = ok_entry = ok_cond = 0
fails = []
for _, r in samp.iterrows():
    mkt = 'SH' if str(r['sym']).zfill(6)[0] in '69' else 'SZ'
    fp = os.path.join(DATA, mkt, f"{str(r['sym']).zfill(6)}.parquet")
    if not os.path.exists(fp):
        continue
    df = pd.read_parquet(fp); df['d'] = df['date'].astype(str)
    try:
        i0 = df.index[df['d'] == r['d0']][0]
        i1 = df.index[df['d'] == r['d1']][0]
    except IndexError:
        continue
    sub = df.iloc[:i1+1].reset_index(drop=True)      # 关键：截断到T1
    close = sub['close'].to_numpy(float); high = sub['high'].to_numpy(float)
    low = sub['low'].to_numpy(float); vol = sub['volume'].to_numpy(float)
    j0 = i0; j1 = len(sub) - 1
    rmax = pd.Series(high).rolling(60).max().to_numpy()
    ph = rmax[j0-1] if j0 >= 60 else np.nan
    tr = np.empty(len(sub)); tr[0] = high[0] - low[0]
    tr[1:] = np.maximum(high[1:]-low[1:], np.maximum(np.abs(high[1:]-close[:-1]),
             np.abs(low[1:]-close[:-1])))
    atr20 = pd.Series(tr).rolling(20).mean().to_numpy()
    atr5 = pd.Series(tr).rolling(5).mean().to_numpy()
    vol20 = pd.Series(vol).rolling(20).mean().to_numpy()
    if np.isfinite(ph) and abs(ph - r['pivot']) < 1e-6:
        ok_pivot += 1
    if abs(close[j1] - r['entry']) < 1e-6:
        ok_entry += 1
    c1 = (vol[j1] <= 0.75*vol20[j1] and tr[j1] <= 0.70*atr20[j1] and atr5[j1] <= 0.85*atr20[j1]
          and close[j1] > ph and low[j0+1:j1+1].min() < close[j0]
          and low[j0+1:j1+1].min() >= ph)
    if c1:
        ok_cond += 1
    else:
        fails.append(r['sym'])
n_chk = ok_entry
print(f'抽样检查 {n_chk} 个事件：')
print(f'  前高一致: {ok_pivot}/{n_chk}   入场价一致: {ok_entry}/{n_chk}   条件复现: {ok_cond}/{n_chk}')
print('  结论:', '通过——信号仅依赖T1及以前数据' if ok_cond == n_chk else f'存在不一致 {len(fails)} 例')

# ================= 2. 止损模拟（跳空感知） =================
def simulate(stop_arr):
    risk = E - stop_arr; ok = risk > 0
    r20 = np.full(N, np.nan); r60 = np.full(N, np.nan)
    p20 = np.full(N, np.nan); p60 = np.full(N, np.nan)
    sd = np.full(N, -1)
    for k in np.flatnonzero(ok):
        s = stop_arr[k]; e = E[k]; rs = risk[k]
        d = -1; xp = np.nan
        for h in range(H):
            if np.isfinite(fl[k, h]) and fl[k, h] < s:
                d = h + 1
                o = fo[k, h]
                xp = o if np.isfinite(o) and o < s else s
                break
        sd[k] = d
        if d > 0:
            if d <= 20:
                r20[k] = (xp-e)/rs; p20[k] = (xp-e)/e
            elif np.isfinite(fc[k, 19]):
                r20[k] = (fc[k, 19]-e)/rs; p20[k] = (fc[k, 19]-e)/e
            r60[k] = (xp-e)/rs; p60[k] = (xp-e)/e
        else:
            if np.isfinite(fc[k, 19]):
                r20[k] = (fc[k, 19]-e)/rs; p20[k] = (fc[k, 19]-e)/e
            if np.isfinite(fc[k, 59]):
                r60[k] = (fc[k, 59]-e)/rs; p60[k] = (fc[k, 59]-e)/e
    return r20, r60, p20, p60, sd

sims = {name: simulate(s) for name, s in
        [('精确', P), ('-3%', P*0.97), ('-5%', P*0.95)]}

# ================= 3. MACD 过滤效果 =================
dif = ev['dif_t1'].to_numpy(); dea = ev['dea_t1'].to_numpy()
masks = {
    '全部事件': np.ones(N, bool),
    'MACD水上(DIF>0且DEA>0)': (dif > 0) & (dea > 0),
    'MACD多头(DIF>DEA)': dif > dea,
    '水上+多头': (dif > 0) & (dea > 0) & (dif > dea),
    '水下(DIF<0)': dif < 0,
}
r20, r60, p20, p60, sd = sims['精确']
rows = []
for name, m in masks.items():
    a20 = r20[m & np.isfinite(r20)]; a60 = r60[m & np.isfinite(r60)]
    stopped = (sd[m] > 0) & np.isfinite(r60[m])
    fake = 0
    for k in np.flatnonzero(stopped):
        d = sd[m][k]; seg = fc[m][k, d:d+10]
        if np.isfinite(seg).any() and np.nanmax(seg) >= E[m][k]:
            fake += 1
    rows.append({
        '组别': name, 'n': int(m.sum()), '占比%': m.mean()*100,
        '胜率20日%': (a20 > 0).mean()*100, '胜率60日%': (a60 > 0).mean()*100,
        '中位R60': np.median(a60), '期望R20': a20.mean(), '期望R60': a60.mean(),
        '≥3R占比%': (a60 >= 3).mean()*100, '≥5R占比%': (a60 >= 5).mean()*100,
        '期望金额%20': p20[m & np.isfinite(p20)].mean()*100,
        '期望金额%60': p60[m & np.isfinite(p60)].mean()*100,
        '止损触发率%': stopped.mean()*100, '假扫损率%': fake/max(stopped.sum(), 1)*100,
    })
dfm = pd.DataFrame(rows)
print('\n二、MACD过滤效果（止损=前高精确）')
print(dfm.round(2).to_string(index=False))
dfm.to_csv(os.path.join(OUT, 'macd_filter.csv'), index=False, encoding='utf-8-sig')

# ================= 4. 最佳设置网格 =================
print('\n三、最佳设置网格（按20日期望金额排序，n>=300）')
grid = []
for sname in ['精确', '-3%', '-5%']:
    sr20, sr60, sp20, sp60, ssd = sims[sname]
    for mname, m in [('全部', np.ones(N, bool)),
                     ('MACD水上多头', (dif > 0) & (dea > 0) & (dif > dea)),
                     ('MACD水上', (dif > 0) & (dea > 0))]:
        for wname, wm in [('全部宽度', np.ones(N, bool)),
                          ('宽度2-8%', (ev['width'] >= .02) & (ev['width'] <= .08))]:
            msk = m & wm
            a20 = sr20[msk & np.isfinite(sr20)]; a60 = sr60[msk & np.isfinite(sr60)]
            if len(a20) < 300:
                continue
            grid.append({
                '止损': sname, 'MACD': mname, '宽度': wname, 'n': int(msk.sum()),
                '胜率%20': (a20 > 0).mean()*100, '期望R20': a20.mean(),
                '期望金额%20': sp20[msk & np.isfinite(sp20)].mean()*100,
                '胜率%60': (a60 > 0).mean()*100, '期望R60': a60.mean(),
                '期望金额%60': sp60[msk & np.isfinite(sp60)].mean()*100,
                '≥3R%': (a60 >= 3).mean()*100,
            })
dg = pd.DataFrame(grid).sort_values('期望金额%20', ascending=False)
print(dg.round(2).to_string(index=False))
dg.to_csv(os.path.join(OUT, 'best_settings_grid.csv'), index=False, encoding='utf-8-sig')

# ================= 5. 图 =================
fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.8))
labs = [r['组别'] for _, r in dfm.iterrows()]
x = np.arange(len(labs))
for ax, col, color, ttl in zip(axes,
        ['期望R60', '≥3R占比%', '胜率60日%'], [BLUE, '#e08b2e', GREEN],
        ['期望R（60日）', '≥3R占比%', '胜率%（60日）']):
    ax.bar(x, dfm[col], color=color, alpha=.85)
    ax.set_xticks(x); ax.set_xticklabels(labs, rotation=28, ha='right', fontsize=8.5)
    ax.set_title(ttl); ax.grid(axis='y', color='#eee')
    for i, v in enumerate(dfm[col]):
        ax.text(i, v, f'{v:.2f}', ha='center', va='bottom', fontsize=8)
    ax.axhline(0, color='k', lw=.8)
fig.suptitle('MACD 同步水上再开仓，有没有帮助？（止损=前高精确）', fontsize=13)
fig.tight_layout(); fig.savefig(os.path.join(FIGS, 'fig11_macd.png'), dpi=150); plt.close(fig)

# 网格图：横向条形 top12
top = dg.head(12).iloc[::-1]
labels = [f"{r['止损']}｜{r['MACD']}｜{r['宽度']}" for _, r in top.iterrows()]
fig, ax = plt.subplots(figsize=(11, 6))
vals = top['期望金额%20'].to_numpy()
cols = [GREEN if v > 0 else RED for v in vals]
ax.barh(np.arange(len(labels)), vals, color=cols, alpha=.85)
for i, (v, n_) in enumerate(zip(vals, top['n'])):
    ax.text(v, i, f' {v:+.2f}%  n={int(n_)}', va='center', fontsize=9)
ax.set_yticks(np.arange(len(labels))); ax.set_yticklabels(labels, fontsize=9)
ax.axvline(0, color='k', lw=.8)
ax.set_xlabel('每笔期望收益%（20日，含止损）')
ax.set_title('最佳设置组合 Top12（按20日期望金额排序）')
ax.grid(axis='x', color='#eee')
fig.tight_layout(); fig.savefig(os.path.join(FIGS, 'fig12_best.png'), dpi=150); plt.close(fig)
print('\n图已输出:', FIGS)
