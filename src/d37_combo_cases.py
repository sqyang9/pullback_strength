# -*- coding: utf-8 -*-
"""
d37_combo_cases.py — 最佳组合（3-5%+≥1.2ATR+箱<22%+trail15%）真实交易案例K线
  大赢4 + 小赢2 + 止损3，画出移动止盈线的逐日演化（与回测完全一致的因果路径）
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei']
plt.rcParams['axes.unicode_minus'] = False

ROOT = r'E:\00_programing\A股数据\research\pullback_strength'
OUT = os.path.join(ROOT, '05_breakout_setup')
CASES = os.path.join(OUT, 'case_kline', 'combo'); os.makedirs(CASES, exist_ok=True)
DATA = os.path.join(ROOT, '01_data', 'stock_hfq')
RED, GREEN, BLUE, PURPLE = '#d64545', '#2e9e6b', '#3b6fd4', '#7d3ac1'

ev = pd.read_parquet(os.path.join(OUT, 'setup_events_scored.parquet')).reset_index(drop=True)
fe = pd.read_parquet(os.path.join(ROOT, '02_build', 'features.parquet'))[
    ['sym', 'd1', 'atr_pct', 'box_h60']]
ev = ev.merge(fe, on=['sym', 'd1'], how='left')
W = ev['width'].to_numpy(float); A = ev['atr_pct'].to_numpy(float); B = ev['box_h60'].to_numpy(float)
idx = np.flatnonzero((W >= .03) & (W < .05) & (W / A >= 1.2) & (B < .22)
                     & np.isfinite(A) & np.isfinite(B))
T = pd.read_parquet(os.path.join(OUT, 'rebreak_trades.parquet'))   # 596笔含R/hold/reason
T = T[T['sym'].astype(str) != 'nan']
pool = T[~T['sym'].astype(str).str.startswith(('900', '200'))]
print('组合交易池:', len(pool))

used_s, picked = set(), []
def pick(df, n, sort, asc=True):
    out = []
    for _, r in df.sort_values(sort, ascending=asc).iterrows():
        if r['sym'] in used_s or r['year'] in used_s:
            continue
        used_s.add(r['sym']); used_s.add(r['year']); out.append(r)
        if len(out) >= n:
            break
    return out

bigs = pick(pool[pool['R'] > 30], 1, 'R', asc=False) + pick(pool[(pool['R'] >= 3) & (pool['R'] <= 10)], 3, 'R', asc=False)
mids = pick(pool[(pool['R'] >= 0.5) & (pool['R'] < 2)], 2, 'R')
loss = pick(pool[pool['R'] <= -0.999], 3, 'hold')
cases = [('大赢', c) for c in bigs] + [('小赢', c) for c in mids] + [('止损', c) for c in loss]
print('选中:', [(t, c['sym'], str(c['d1'])[:10], round(c['R'], 1)) for t, c in cases])

evk = ev.set_index(ev['sym'].astype(str) + '|' + ev['d1'].astype(str).str[:10])
FL = ev[[f'fl{h}' for h in range(1, 61)]].to_numpy(float)
FC = ev[[f'fc{h}' for h in range(1, 61)]].to_numpy(float)
FO = ev[[f'fo{h}' for h in range(1, 61)]].to_numpy(float)


def draw(ax, axv, tag, row):
    key = f"{row['sym']}|{str(row['d1'])[:10]}"
    e = evk.loc[key]
    # 找事件行号
    mask = (ev['sym'].astype(str) == str(row['sym'])) & (ev['d1'].astype(str).str[:10] == str(row['d1'])[:10])
    k = int(np.flatnonzero(mask)[0])
    sym = str(row['sym'])
    mkt = 'SH' if sym.startswith(('6', '9')) else 'SZ'
    w0 = pd.read_parquet(os.path.join(DATA, mkt, f'{sym}.parquet'))
    w0['d'] = w0['date'].astype(str)
    i0 = w0.index[w0['d'] == str(e['d0'])[:10]][0]
    i1 = w0.index[w0['d'] == str(row['d1'])[:10]][0]
    hold = int(row['hold'])
    b = min(len(w0) - 1, i1 + hold + 12)
    w = w0.iloc[max(0, i0 - 45):b + 1].reset_index(drop=True)
    n = len(w); i0x, i1x = i0 - max(0, i0 - 45), i1 - max(0, i0 - 45)
    P, E = float(e['pivot']), float(e['entry'])

    # 因果重演移动止盈路径（与run()一致）
    stops, hws = [P], [E]
    stop, hw = P, E
    fl, fc, fo = FL[k], FC[k], FO[k]
    exit_h = None
    for h in range(min(hold, 60)):
        lo = fl[h]
        if lo == lo and lo < stop:
            exit_h = h + 1
            stops.append(stop); hws.append(hw)
            break
        if fc[h] != fc[h]:
            break
        if fc[h] > hw:
            hw = fc[h]
        c = hw * (1 - .15)
        if c > stop:
            stop = c
        stops.append(stop); hws.append(hw)
    # 画K线
    for j in range(n):
        o, c, h_, l = w.loc[j, ['open', 'close', 'high', 'low']]
        col = RED if c >= o else GREEN
        ax.vlines(j, l, h_, color=col, lw=.6)
        ax.add_patch(Rectangle((j - .3, min(o, c)), .6, abs(c - o) + 1e-9,
                               facecolor=col, edgecolor=col))
        axv.bar(j, w.loc[j, 'volume'] / 1e6, color=col, width=.6)
    # 前高、突破等待区
    ax.axhline(P, color=RED, ls='--', lw=1.4)
    ax.axvspan(i0x, i1x, color='#fff3cd', alpha=.5)
    axv.axvspan(i0x, i1x, color='#fff3cd', alpha=.5)
    # 移动止盈线（入场后）
    if len(stops) > 1:
        ys = np.arange(i1x + 1, i1x + 1 + len(stops) - 1)
        ax.plot(ys, stops[1:], color=PURPLE, lw=1.8, drawstyle='steps-post', zorder=5)
    ax.scatter([i0x], [w.loc[i0x, 'close']], s=45, color='#e08b2e', zorder=6)
    ax.scatter([i1x], [E], marker='^', s=90, color=BLUE, zorder=6)
    if exit_h:
        ex_i = i1x + exit_h
        if ex_i < n:
            ax.scatter([ex_i], [w.loc[ex_i, 'close']], marker='X', s=95, color='black', zorder=7)
    R = row['R']
    res = f'R={R:+.1f}（{hold}日）' if R > -0.999 else f'止损−1R（第{hold}日）'
    ax.set_title(f"[{tag}] {sym} {str(row['d1'])[:10]}  箱{B[k]*100:.0f}% 宽{W[k]*100:.1f}%  {res}",
                 fontsize=11)
    ax.plot(np.arange(n), w['close'].rolling(20).mean(), color='#e08b2e', lw=.9, alpha=.6)
    ax.grid(color='#eee', lw=.5); axv.grid(color='#eee', lw=.5)
    ax.tick_params(labelsize=7); axv.tick_params(labelsize=6)
    step = max(1, n // 5)
    axv.set_xticks(np.arange(n)[::step])
    axv.set_xticklabels(w['d'].iloc[::step], rotation=25, fontsize=6)


fig, axes = plt.subplots(3, 3, figsize=(19, 14),
                         gridspec_kw={'height_ratios': [3, 3, 3]})
for i, (tag, row) in enumerate(cases[:9]):
    ax = axes.flat[i]
    axv = ax.inset_axes([0, -0.0, 1, 0.22])
    ax.tick_params(labelbottom=False)
    draw(ax, axv, tag, row)
fig.suptitle('fig35 最佳组合真实交易案例（紫线=移动止盈线15%，X=出场，黄区=突破→压缩，红虚线=前高/止损）',
             fontsize=13)
fig.tight_layout(rect=(0, 0, 1, .96))
fig.savefig(os.path.join(OUT, 'figs', 'fig35_combo_cases.png'), dpi=130)
plt.close(fig)

# 单图（可放大）
for i, (tag, row) in enumerate(cases[:9]):
    fig, (ax, axv) = plt.subplots(2, 1, figsize=(13, 7), sharex=True,
                                  gridspec_kw={'height_ratios': [3.2, 1]})
    draw(ax, axv, tag, row)
    fig.tight_layout()
    fig.savefig(os.path.join(CASES, f'combo_{i}_{row["sym"]}.png'), dpi=140)
    plt.close(fig)
print('saved fig35 + 9 single charts ->', CASES)
