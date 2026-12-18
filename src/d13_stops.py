# -*- coding: utf-8 -*-
"""
d13_stops.py — 止损类别研究：前高精确价 vs 前高下方偏移 vs ATR止损 vs 压缩日低点止损
问题：止损放前高以下一点点，能否降低"假扫损"概率、改善期望？
模拟口径：跳空感知出场（开盘<止损价则按开盘成交，否则按止损价成交），R=盈利/该变体止损宽度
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

RED, GREEN, BLUE = '#d64545', '#2e9e6b', '#3b6fd4'
H = 60

ev = pd.read_parquet(os.path.join(OUT, 'setup_events_scored.parquet'))
N = len(ev)
fl = ev[[f'fl{h}' for h in range(1, H+1)]].to_numpy()
fc = ev[[f'fc{h}' for h in range(1, H+1)]].to_numpy()
fo = ev[[f'fo{h}' for h in range(1, H+1)]].to_numpy()
E  = ev['entry'].to_numpy()
P  = ev['pivot'].to_numpy()
LOW1 = ev['low_t1'].to_numpy()
ATR  = ev['atr20_t1'].to_numpy()

VARIANTS = [
    ('前高精确',        P),
    ('前高-0.5%',      P*0.995),
    ('前高-1%',        P*0.99),
    ('前高-2%',        P*0.98),
    ('前高-3%',        P*0.97),
    ('前高-5%',        P*0.95),
    ('入场价-1×ATR20', E - ATR),
    ('压缩日低点-0.3%', LOW1*0.997),
]

def simulate(stop_arr):
    """返回 r20, r60, stop_day（-1=未触发），以及金额收益率 pct20, pct60"""
    risk = E - stop_arr
    ok = risk > 0
    r20 = np.full(N, np.nan); r60 = np.full(N, np.nan)
    p20 = np.full(N, np.nan); p60 = np.full(N, np.nan)
    sd  = np.full(N, -1)
    for k in np.flatnonzero(ok):
        s = stop_arr[k]; e = E[k]; rs = risk[k]
        d = -1; exit_px = np.nan
        for h in range(H):
            if np.isfinite(fl[k, h]) and fl[k, h] < s:
                d = h + 1
                o = fo[k, h]
                exit_px = o if np.isfinite(o) and o < s else s
                break
        sd[k] = d
        if d > 0:
            if d <= 20:
                r20[k] = (exit_px - e) / rs; p20[k] = (exit_px - e) / e
            elif np.isfinite(fc[k, 19]):
                r20[k] = (fc[k, 19] - e) / rs; p20[k] = (fc[k, 19] - e) / e
            r60[k] = (exit_px - e) / rs; p60[k] = (exit_px - e) / e
        else:
            if np.isfinite(fc[k, 19]):
                r20[k] = (fc[k, 19] - e) / rs; p20[k] = (fc[k, 19] - e) / e
            if np.isfinite(fc[k, 59]):
                r60[k] = (fc[k, 59] - e) / rs; p60[k] = (fc[k, 59] - e) / e
    return r20, r60, sd, p20, p60

rows = []
results = {}
for name, sarr in VARIANTS:
    r20, r60, sd, p20, p60 = simulate(sarr)
    a = r60[np.isfinite(r60)]
    a20 = r20[np.isfinite(r20)]
    p60v = p60[np.isfinite(p60)]
    p20v = p20[np.isfinite(p20)]
    wmed = np.median((E[(sarr > 0) & np.isfinite(sarr)] - sarr[(sarr > 0) & np.isfinite(sarr)]) / E[(sarr > 0) & np.isfinite(sarr)]) * 100
    stopped = (sd > 0) & np.isfinite(r60)
    # 假扫损：被止损后10个交易日内收盘重新站回入场价上方
    fake = 0
    for k in np.flatnonzero(stopped):
        d = sd[k]
        seg = fc[k, d:d+10]
        if np.isfinite(seg).any() and np.nanmax(seg) >= E[k]:
            fake += 1
    nstop = int(stopped.sum())
    rows.append({
        '变体': name, '有效n': len(a),
        '止损触发率%': nstop / N * 100,
        '胜率20日%': (a20 > 0).mean() * 100,
        '胜率60日%': (a > 0).mean() * 100,
        '中位R60': np.median(a), '期望R60': a.mean(), '期望R20': a20.mean(),
        '≥3R占比%': (a >= 3).mean() * 100, '≥5R占比%': (a >= 5).mean() * 100,
        '平均亏损R': a[a <= 0].mean(),
        '止损宽度中位%': wmed,
        '期望金额%20': p20v.mean() * 100, '期望金额%60': p60v.mean() * 100,
        '假扫损率%': fake / max(nstop, 1) * 100,   # 止损单中假扫损占比
        '假扫损占全部事件%': fake / N * 100,
    })
    results[name] = (r20, r60, sd)

dfv = pd.DataFrame(rows)
print(dfv.round(3).to_string(index=False))
dfv.to_csv(os.path.join(OUT, 'stop_variants.csv'), index=False, encoding='utf-8-sig')

# ---------- 图8：止损变体对比 ----------
labels = [r['变体'] for _, r in dfv.iterrows()]
x = np.arange(len(labels))
fig, axes = plt.subplots(1, 3, figsize=(15, 5))
axes[0].bar(x, dfv['止损触发率%'], color=RED, alpha=.8)
axes[0].set_title('止损触发率%')
axes[1].bar(x, dfv['期望R60'], color=BLUE, alpha=.8)
axes[1].set_title('期望（均值R，60日）')
axes[2].bar(x, dfv['≥3R占比%'], color='#e08b2e', alpha=.8)
axes[2].set_title('≥3R占比%')
for ax in axes:
    ax.set_xticks(x); ax.set_xticklabels(labels, rotation=35, ha='right', fontsize=9)
    ax.grid(axis='y', color='#eee')
    for i, v in enumerate(ax.containers[0]):
        ax.text(v.get_x() + v.get_width()/2, v.get_height(), f'{v.get_height():.2f}' if v.get_height() < 50 else f'{v.get_height():.0f}',
                ha='center', va='bottom', fontsize=8)
fig.suptitle('止损放哪里更好：前高 vs 前高下方偏移 vs ATR vs 压缩日低点', fontsize=13)
fig.tight_layout(); fig.savefig(os.path.join(FIGS, 'fig8_stop_variants.png'), dpi=150); plt.close(fig)

# ---------- 前高下方偏移的"救命"分析 ----------
base_r20, base_r60, base_sd = results['前高精确']
base_stop = base_sd > 0
fig, axes = plt.subplots(1, 2, figsize=(12.5, 5))
deltas, saved_n, saved_r, fake_rates, exps = [], [], [], [], []
for name, _, _ in [(v[0], 0, 0) for v in VARIANTS[:6]]:
    r20, r60, sd = results[name]
    saved = base_stop & (sd < 0)          # 基准被扫、宽止损躲过
    deltas.append(name); saved_n.append(saved.sum())
    saved_r.append(np.nanmean(r60[saved]) if saved.sum() else 0)
    fake_rates.append(dfv.loc[dfv['变体'] == name, '假扫损占全部事件%'].iloc[0])
    exps.append(dfv.loc[dfv['变体'] == name, '期望R60'].iloc[0])
ax = axes[0]
ax.bar(deltas, saved_n, color=GREEN, alpha=.85)
for i, v in enumerate(saved_n):
    ax.text(i, v, f'{int(v)}', ha='center', va='bottom', fontsize=10)
ax.set_title(f'躲过扫损的事件数（基准被扫 {int(base_stop.sum())} 单中）')
ax.set_ylabel('事件数'); ax.tick_params(axis='x', rotation=30, labelsize=9)
ax.grid(axis='y', color='#eee')
ax = axes[1]
ax.bar(deltas, saved_r, color=BLUE, alpha=.85)
for i, v in enumerate(saved_r):
    ax.text(i, v, f'{v:+.1f}R', ha='center', va='bottom', fontsize=10)
ax.set_title('被躲过单子的平均结果R（这些就是"假扫损"本可赚到的钱）')
ax.tick_params(axis='x', rotation=30, labelsize=9)
ax.grid(axis='y', color='#eee')
fig.suptitle('止损下移δ后：躲过了多少次假扫损，这些单子原本值多少R', fontsize=13)
fig.tight_layout(); fig.savefig(os.path.join(FIGS, 'fig9_shakeout.png'), dpi=150); plt.close(fig)

# ---------- 板块强度加分项 ----------
try:
    sm = pd.read_parquet(os.path.join(ROOT, '01_data', 'stock_sector.parquet'))
    sm.columns = [c.lower() for c in sm.columns]
    codecol = 'code' if 'code' in sm.columns else 'sym'
    ss = pd.read_parquet(os.path.join(ROOT, '02_build', 'sector_strength.parquet'))[
        ['date', 'sector', 'rank_pct', 'is_strong']]
    ev2 = ev.copy()
    ev2['code'] = ev2['sym'].astype(str).str.zfill(6)
    smu = sm.drop_duplicates(codecol)[[codecol, 'sector', 'sector_name']]
    ev2 = ev2.merge(smu, left_on='code', right_on=codecol, how='left')
    ev2['date_t1'] = pd.to_datetime(ev2['d1'])
    ev2 = ev2.merge(ss, left_on=['date_t1', 'sector'], right_on=['date', 'sector'], how='left')
    ev2['grp'] = np.where(ev2['is_strong'] == True, '强势板块(T1日)',
                 np.where(ev2['is_strong'] == False, '非强势板块', '无板块归属'))
    g = ev2.dropna(subset=['r60']).groupby('grp')
    comp = pd.DataFrame({
        'n': g.size(),
        '胜率60日%': g['r60'].apply(lambda s: (s > 0).mean() * 100),
        '期望R60': g['r60'].mean(),
        '中位R60': g['r60'].median(),
        '≥3R占比%': g['r60'].apply(lambda s: (s >= 3).mean() * 100),
        '止损触发率%': ev2.groupby('grp').apply(
            lambda s: ((s['stop_day'] > 0) & s['r60'].notna()).mean() * 100, include_groups=False),
    })
    comp = comp.reindex(['强势板块(T1日)', '非强势板块', '无板块归属'])
    print(comp.round(2).to_string())
    comp.to_csv(os.path.join(OUT, 'sector_compare.csv'), encoding='utf-8-sig')
    # 强度分位
    ev3 = ev2.dropna(subset=['r60', 'rank_pct']).copy()
    ev3['rq'] = pd.qcut(ev3['rank_pct'], 5, labels=['最弱20%','次弱','中间','次强','最强20%'])
    gq = ev3.groupby('rq', observed=True)
    quint = pd.DataFrame({
        'n': gq.size(),
        '胜率%': gq['r60'].apply(lambda s: (s > 0).mean() * 100),
        '期望R': gq['r60'].mean(),
        '≥3R占比%': gq['r60'].apply(lambda s: (s >= 3).mean() * 100),
    })
    print(quint.round(2).to_string())
    quint.to_csv(os.path.join(OUT, 'sector_quintile.csv'), encoding='utf-8-sig')

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5))
    labs = ['最弱20%','次弱','中间','次强','最强20%']
    xq = np.arange(5)
    axes[0].bar(xq, quint['期望R'], color=BLUE, alpha=.85)
    axes[0].set_xticks(xq); axes[0].set_xticklabels(labs, fontsize=9)
    axes[0].set_title('期望R（按板块20日动量强度五分位）')
    axes[1].bar(xq, quint['≥3R占比%'], color='#e08b2e', alpha=.85)
    axes[1].set_xticks(xq); axes[1].set_xticklabels(labs, fontsize=9)
    axes[1].set_title('≥3R占比%')
    for ax in axes:
        ax.grid(axis='y', color='#eee')
        for i, v in enumerate(ax.containers[0]):
            ax.text(v.get_x()+v.get_width()/2, v.get_height(), f'{v.get_height():.2f}',
                    ha='center', va='bottom', fontsize=9)
    fig.suptitle('加分项：板块强度对突破-回踩形态的影响', fontsize=13)
    fig.tight_layout(); fig.savefig(os.path.join(FIGS, 'fig10_sector.png'), dpi=150); plt.close(fig)
except Exception as ex:
    print('板块强度分析失败:', ex)

print('\n图已输出:', FIGS)
