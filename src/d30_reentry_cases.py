"""二次入场案例 K 线（d30）"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

ROOT = r'E:\00_programing\A股数据\research\pullback_strength'
OUT = os.path.join(ROOT, '05_breakout_setup')
DATA = os.path.join(ROOT, '01_data', 'stock_hfq')
CASES = os.path.join(OUT, 'case_kline', 'reentry')
os.makedirs(CASES, exist_ok=True)

plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei']
plt.rcParams['axes.unicode_minus'] = False
RED, GREEN, BLUE, ORANGE, GRAY, PURPLE = '#d64545', '#2e9e6b', '#3b6fd4', '#e08a2e', '#8a8a8a', '#7b52ab'


def load(sym):
    mkt = 'SH' if sym[0] in '69' else 'SZ'
    df = pd.read_parquet(os.path.join(DATA, mkt, f'{sym}.parquet'))
    df['dt'] = pd.to_datetime(df['date'].astype(str))
    return df.reset_index(drop=True)


def draw(ax, df, row, tag):
    o = df['open'].to_numpy(float); h = df['high'].to_numpy(float)
    l = df['low'].to_numpy(float); c = df['close'].to_numpy(float)
    pos = {d: i for i, d in enumerate(df['dt'])}
    i1 = pos[pd.Timestamp(str(row['d1']))]
    i2 = pos[pd.Timestamp(str(row['repair_date']))]
    hold = int(row['hold']) if np.isfinite(row['hold']) else 30
    a = max(0, i1 - 28); b = min(len(df) - 1, i2 + hold + 8)
    piv = float(row['pivot']); e1 = float(row['entry'])
    e2 = float(row['entry']); stop = float(row['stop'])

    # 二次入场的 entry 是 v3 的 entry 列；首次 entry 从 pivot/width 反推不可靠，用 events 对齐
    xs = np.arange(a, b + 1)
    for k in xs:
        col = RED if c[k] >= o[k] else GREEN
        ax.plot([k, k], [l[k], h[k]], color=col, lw=.75, zorder=2)
        y0, y1 = (o[k], c[k]) if c[k] >= o[k] else (c[k], o[k])
        ax.add_patch(Rectangle((k - .33, y0), .66, max(y1 - y0, 1e-6),
                               facecolor=col if c[k] < o[k] else 'white',
                               edgecolor=col, lw=.75, zorder=3))

    # 前高线 & 二次止损线
    ax.axhline(piv, color='k', ls='--', lw=1.1, zorder=4)
    ax.axhline(stop, color=GREEN, ls=':', lw=1.2, zorder=4)
    ax.text(b, piv, ' 前高', fontsize=8, va='bottom', color='k')
    ax.text(b, stop, ' 止损=前高-1ATR', fontsize=8, va='top', color=GREEN)

    # 首次入场（用 pivot 与宽度的关系定位：e1=pivot/(1-width)）
    w1 = float(row['width'])
    first_entry = piv / (1 - w1)
    ax.scatter([i1], [first_entry], marker='^', s=95, color=BLUE, zorder=6)
    ax.annotate('首次入场', (i1, first_entry), textcoords='offset points', xytext=(-6, 14),
                fontsize=8.5, color=BLUE, ha='right')
    # 首次止损点：入场后最低价跌破前高的那根
    st_i = None
    for k in range(i1 + 1, min(i1 + 61, len(df))):
        if l[k] < piv:
            st_i = k
            break
    if st_i is not None:
        ax.scatter([st_i], [piv], marker='x', s=70, color=RED, lw=2, zorder=7)
        ax.annotate('止损', (st_i, piv), textcoords='offset points', xytext=(4, -16),
                    fontsize=8.5, color=RED)
    # 修复点
    ax.scatter([i2], [c[i2]], marker='D', s=60, color=ORANGE, zorder=7)
    ax.annotate('修复', (i2, c[i2]), textcoords='offset points', xytext=(2, 16),
                fontsize=8.5, color=ORANGE)

    # 二次入场 + 移动止盈轨迹
    ax.scatter([i2], [e2], marker='^', s=110, color=PURPLE, zorder=8)
    st, hw = stop, e2
    traj_x, traj_y = [i2], [st]
    exit_i, exit_px = None, None
    for k in range(1, hold + 1):
        j = i2 + k
        if j >= len(df):
            break
        if l[j] < st:
            exit_i = j
            exit_px = o[j] if o[j] < st else st
            break
        if c[j] > hw:
            hw = c[j]
        st = max(st, hw * .85)
        traj_x.append(j); traj_y.append(st)
        exit_i, exit_px = j, c[j]
    ax.plot(traj_x, traj_y, color=PURPLE, lw=1.6, alpha=.9, zorder=5)
    if exit_i is not None:
        ax.scatter([exit_i], [exit_px], marker='X', s=110, color='k', zorder=9)
        ax.annotate(f"出场 {row['R']:+.1f}R", (exit_i, exit_px), textcoords='offset points',
                    xytext=(-10, -22), fontsize=9.5, color='k', ha='right', fontweight='bold')

    ax.set_xlim(a - 1, b + 7)
    lo = min(l[a:b + 1].min(), stop) * .97
    hi = max(h[a:b + 1].max(), first_entry) * 1.03
    ax.set_ylim(lo, hi)
    ax.set_title(f"{row['sym']}  {str(row['d1'])[:7]} ｜ 修复{int(row['repair_days'])}日 ｜ "
                 f"二次入场 {row['R']:+.1f}R ({row['pct'] * 100:+.1f}%)",
                 fontsize=11.5, color=RED if row['R'] > 0 else GREEN)
    ticks = np.linspace(a, b, 5).astype(int)
    ax.set_xticks(ticks)
    ax.set_xticklabels([df['dt'][k].strftime('%y-%m-%d') for k in ticks], fontsize=8.5)
    ax.grid(alpha=.18)


def main():
    fin = pd.read_parquet(os.path.join(OUT, 'reentry_final.parquet'))
    fin['sym'] = fin['sym'].astype(str).str.zfill(6)
    picks = []
    for sym, d in [('600226', '2022-07-29'), ('000544', '2014-08-20'),
                   ('601212', '2025-10-27'), ('601866', '2015-01-13')]:
        s = fin[(fin['sym'] == sym) & (fin['d1'].astype(str).str.startswith(d))]
        if len(s):
            picks.append(s.iloc[0])
    # 一个二次止损案例（修复2日、宽度接近5%）
    loss = fin[(fin['R'] <= -0.95) & (fin['year'] >= 2020) & (fin['repair_days'] == 2)]
    if len(loss):
        picks.append(loss.sort_values('d1').iloc[len(loss) // 2])

    fig, axes = plt.subplots(2, 2, figsize=(16, 9.6))
    for ax, row in zip(axes.ravel(), picks):
        draw(ax, load(row['sym']), row, f"{row['sym']}")
    for ax in axes.ravel()[len(picks):]:
        ax.axis('off')
    plt.tight_layout()
    plt.savefig(os.path.join(OUT, 'figs', 'fig30_reentry_cases.png'), dpi=150, bbox_inches='tight')
    plt.close()

    for _, row in fin[fin['sym'].isin([p['sym'] for p in picks])].iterrows():
        if any(row['sym'] == p['sym'] and str(row['d1']) == str(p['d1']) for p in picks):
            fig, ax = plt.subplots(figsize=(9, 5.4))
            draw(ax, load(row['sym']), row, row['sym'])
            plt.tight_layout()
            plt.savefig(os.path.join(CASES, f"{row['sym']}_{str(row['d1'])[:10]}.png"),
                        dpi=150, bbox_inches='tight')
            plt.close()
    print('案例完成:', [f"{p['sym']} {p['R']:+.1f}R" for p in picks])


if __name__ == '__main__':
    main()
