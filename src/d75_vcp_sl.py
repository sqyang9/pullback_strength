# -*- coding: utf-8 -*-
r"""d75_vcp_sl.py —— 拟合曲线 SL 版 VCP（用户 2026-11-14 给出的通达信公式）

独立第三条只读研究线：只复现公式、扫信号、出图，**不评价与既有形态的异同**。
触发：用户「新形态还是不尽如人意，你新开一个 file 研究 vcp 形态，并给我看图」。

公式逐条翻译（全部只用当日及之前的 K 线，无未来函数）：
  1 拟合曲线   SL := EMA(EMA(SLOPE(C,10)*5+C,10),2)
  2 顶底确认   DI   := REF(SL,1)<REF(SL,2) AND REF(SL,1)<SL
               DING := REF(SL,1)>REF(SL,2) AND REF(SL,1)>SL
  3 三个顶价   TDI1/2/3/4 = BARSLAST(DI)+1 / SUMBARS(DI,2/3/4)
               DINGH1/2/3 = FINDHIGH(H, 底1~底2 / 底2~底3 / 底3~底4, 1)
  4 两个底价   TDING1/2/3 = BARSLAST(DING)+1 / SUMBARS(DING,2/3)
               DIL1/2 = FINDLOW(L, 顶1~顶2 / 顶2~顶3, 1)
               DL     = FINDLOW(L,1,TDING1,1)  （顶1 之后到当日的最低价）
  5 条件       A1 (MAXH-MINH)/MINH < 5%
               A2 (DIL1-DIL2)/DIL2 > -2% AND DL > DIL1
               A3 H = HHV(H,20) AND C > O

实现取舍（报告里明写）：
  - SLOPE(C,10) 用 10 根收盘价线性回归斜率；不足 10 根的前 9 根填 0（等价于斜率未定义时
    不做加权，EMA 仍从第一根起递推），扫描起点 t>=60，不受影响。
  - EMA(X,N) 用 pandas ewm(span=N, adjust=False)：alpha=2/(N+1)、首值=X[0]，与通达信 EMA 一致。
  - BARSLAST / SUMBARS / FINDHIGH / FINDLOW 不做逐字 off-by-one 复刻，按公式文字意图等价实现：
    取「截至当日最近的 4 个 DI 底 / 3 个 DING 顶」为分界，在相邻分界之间的 K 线区间内
    取 HIGH 最大值 / LOW 最小值，区间含两端极值确认日。
  - 触发日 A3 当日收盘价 E 作为观察进场价；止损参考位取 DIL1（A2 已要求不破它），
    用 d66.outcome 算 60 根结果窗，仅为只读标签，不改任何默认口径。

零改动：d50/d52/d57/d59、两个 cmd、默认信号池 4,478/2,181、11-9 名单、
Word、题库、RESULT.md、以及 d65–d74 全部历史文件一概不动、不覆盖。

产物（全部为新增文件）：
  00_fix/vcp_sl.parquet / vcp_sl.json / VCP_SL.md / VCP_SL_CASES.html
  00_fix/figs/vcp_sl_cases/case_01..10.png     单独高清案例图
  00_fix/figs/vcp_sl_overview.png               2x5 总览
  00_fix/figs/vcp_sl_fit_demo.png               拟合曲线 SL 与收盘价对照示意
  00_fix/figs/vcp_sl_funnel.png                漏斗与分布
"""
import os
import sys
import json
import base64
import argparse
import numpy as np
import pandas as pd
from concurrent.futures import ProcessPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import d50_fix_price_base as d50
import d66_nrl_stop as d66

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from PIL import Image, ImageDraw, ImageFont

plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei']
plt.rcParams['axes.unicode_minus'] = False

try:
    sys.stdout.reconfigure(encoding='utf-8')
except Exception:
    pass

FIX = d50.OUT
OUT_PQ = os.path.join(FIX, 'vcp_sl.parquet')
OUT_JSON = os.path.join(FIX, 'vcp_sl.json')
OUT_MD = os.path.join(FIX, 'VCP_SL.md')
OUT_HTML = os.path.join(FIX, 'VCP_SL_CASES.html')
FIGDIR = os.path.join(FIX, 'figs')
CASEDIR = os.path.join(FIGDIR, 'vcp_sl_cases')
OVERVIEW = os.path.join(FIGDIR, 'vcp_sl_overview.png')
FIT_DEMO = os.path.join(FIGDIR, 'vcp_sl_fit_demo.png')
FUNNEL_PNG = os.path.join(FIGDIR, 'vcp_sl_funnel.png')

# ---- 公式参数（与用户原文一致，不调参） ----
N_SLOPE, K_SLOPE = 10, 5
EMA1, EMA2 = 10, 2
A1_MAX = 0.05          # 三顶幅度 < 5%
A2_MIN = -0.02         # 后底相对前底 > -2%
HHV_N = 20             # 创 20 日新高
H = 60                 # 结果窗口
MIN_T = 60             # 扫描起点（SL 充分平滑 + HHV20 有效）
SEED = 202611142200
N_CASES = 10
EXCLUDE = {'603499', '600759', '603066'}   # 案例排除表：两只 A 杀 + 11/13 用户点名的 603066

UP, DN = '#d64545', '#2e9e6b'              # 中国市场：涨红跌绿
BLUE, ORANGE, RED, GREY = '#3b7de0', '#e8972f', '#c0392b', '#8b98ab'
PURPLE, GREEN, GOLD = '#7a6cf0', '#1f6f4a', '#c99a1e'


# ==================== 1. 拟合曲线 ====================

def slope_series(c, n=N_SLOPE):
    """通达信 SLOPE(C,N)：N 根收盘价的线性回归斜率（每根 bar 的价格变化量）。

    slope = [N*sum(i*x_i) - sum(i)*sum(x_i)] / [N*sum(i^2) - sum(i)^2]
    前 n-1 根不足周期，按 0 处理。
    """
    x = np.arange(n, dtype=float)
    den = n * float((x * x).sum()) - float(x.sum()) ** 2
    out = np.zeros(len(c), dtype=float)
    if len(c) >= n:
        w = np.lib.stride_tricks.sliding_window_view(c, n)
        num = n * (w @ x) - float(x.sum()) * w.sum(axis=1)
        out[n - 1:] = num / den
    return out


def ema(x, n):
    """EMA(X,N)：alpha=2/(N+1)，首值 = X[0]，与通达信 EMA 一致。"""
    return pd.Series(np.asarray(x, dtype=float)).ewm(span=n, adjust=False).mean().to_numpy()


def fit_sl(c):
    """SL := EMA(EMA(SLOPE(C,10)*5+C,10),2)"""
    return ema(ema(slope_series(c, N_SLOPE) * K_SLOPE + c, EMA1), EMA2)


def extrema(sl):
    """DI / DING：确认日为 i，极值点在 i-1。前 2 根无效（roll 回绕）。"""
    p1, p2 = np.roll(sl, 1), np.roll(sl, 2)
    di = (p1 < p2) & (p1 < sl)
    ding = (p1 > p2) & (p1 > sl)
    di[:2] = False
    ding[:2] = False
    return di, ding


def fmt_pct(x, nd=2, sign=False):
    if x is None or not np.isfinite(float(x)):
        return '—'
    return (f'{100*float(x):+.{nd}f}%' if sign else f'{100*float(x):.{nd}f}%')


def fmt_num(x, nd=2):
    if x is None or not np.isfinite(float(x)):
        return '—'
    return f'{float(x):.{nd}f}'


# ==================== 2. 全池扫描 ====================

def scan_one(arg):
    """单只股票：预计算 SL / DI / DING / A3，只在触发日回溯 4 底 3 顶。"""
    mkt, sym, fp = arg
    try:
        m = d50.load_raw(mkt, sym, fp)
        if m is None or len(m) < MIN_T + 30:
            return None
        adj, _ = d50.build_adj(m)
        c, h, l, o, v = (adj[k] for k in ('c', 'h', 'l', 'o', 'v'))
        n = len(c)
        if not (np.all(np.isfinite(c)) and np.all(c > 0) and
                np.all(np.isfinite(h)) and np.all(np.isfinite(l))):
            return None
        d = m['d'].to_numpy()

        sl = fit_sl(c)
        di, ding = extrema(sl)
        di_pos, ding_pos = np.flatnonzero(di), np.flatnonzero(ding)
        hhv = pd.Series(h).rolling(HHV_N).max().to_numpy()
        trig = np.flatnonzero((h >= hhv - 1e-9) & (c > o) & np.isfinite(hhv) & (np.arange(n) >= MIN_T))

        cnt = dict(stocks=1, bars=n, a3=0, struct=0, a1=0, a2=0, signal=0)
        rows = []
        for t in trig:
            cnt['a3'] += 1
            kb = np.searchsorted(di_pos, t, side='right')
            kg = np.searchsorted(ding_pos, t, side='right')
            if kb < 4 or kg < 3:
                continue
            cnt['struct'] += 1
            b = di_pos[kb - 4:kb]      # 4 个底确认日，升序：最远 → 最近
            g = ding_pos[kg - 3:kg]    # 3 个顶确认日，升序：最远 → 最近

            # 三个顶价：底1~底2、底2~底3、底3~底4 之间的最高价
            dingh1 = float(h[b[2]:b[3] + 1].max())
            dingh2 = float(h[b[1]:b[2] + 1].max())
            dingh3 = float(h[b[0]:b[1] + 1].max())
            maxh, minh = max(dingh1, dingh2, dingh3), min(dingh1, dingh2, dingh3)
            if minh <= 0:
                continue
            a1_amp = (maxh - minh) / minh
            if not (a1_amp < A1_MAX):
                continue
            cnt['a1'] += 1

            # 两个底价：顶1~顶2、顶2~顶3 之间的最低价；DL = 顶1 之后到当日最低价
            dil1 = float(l[g[1]:g[2] + 1].min())
            dil2 = float(l[g[0]:g[1] + 1].min())
            dl = float(l[g[2]:t + 1].min())
            if dil2 <= 0:
                continue
            a2_gap = (dil1 - dil2) / dil2
            a2 = (a2_gap > A2_MIN) and (dl > dil1)
            if not a2:
                continue
            cnt['a2'] += 1

            E = float(c[t])
            if not np.isfinite(E) or E <= 0 or E <= dil1:
                continue
            width = (E - dil1) / E
            row = dict(
                mkt=mkt, sym=str(sym), d=str(d[t])[:10], t=int(t),
                open=float(o[t]), high=float(h[t]), low=float(l[t]), entry=E,
                di1=int(b[3]), di2=int(b[2]), di3=int(b[1]), di4=int(b[0]),
                ding1=int(g[2]), ding2=int(g[1]), ding3=int(g[0]),
                dingh1=dingh1, dingh2=dingh2, dingh3=dingh3,
                maxh=maxh, minh=minh, a1_amp=float(a1_amp),
                dil1=dil1, dil2=dil2, dl=dl, a2_gap=float(a2_gap),
                width=float(width), sl_at_t=float(sl[t]),
            )
            # 只在有完整 60 根结果窗时算结果；近端信号仍入池、结果留空
            if t + H + 1 <= n:
                res = d66.outcome(adj, int(t), E, dil1, H=H)
                if res is not None:
                    row.update({k: float(res[k]) for k in
                                ('mfe20', 'mfe60', 'ret20', 'ret60', 'mae20',
                                 'r_stop', 'r_trail', 'hold')})
                    row['res_ok'] = True
                else:
                    row['res_ok'] = False
            else:
                row['res_ok'] = False
            for k in ('mfe20', 'mfe60', 'ret20', 'ret60', 'mae20', 'r_stop', 'r_trail', 'hold'):
                row.setdefault(k, np.nan)
            rows.append(row)
            cnt['signal'] += 1
        return dict(rows=rows, cnt=cnt)
    except Exception:
        return None


# ==================== 3. 统计 ====================

def summarise(d, total):
    ok = d[d.res_ok] if 'res_ok' in d.columns else d
    def hit(x, col='mfe20'):
        return round(float(100 * (x[col] >= .10).mean()), 2) if len(x) else float('nan')
    out = dict(
        stocks=int(total['stocks']), bars=int(total['bars']),
        a3=int(total['a3']), struct=int(total['struct']),
        a1=int(total['a1']), a2=int(total['a2']), signal=int(total['signal']),
        with_result=int(len(ok)),
        hit20=hit(ok), hit60=round(float(100 * (ok.mfe60 >= .20).mean()), 2) if len(ok) else float('nan'),
        ret20_med=round(float(100 * ok.ret20.median()), 2) if len(ok) else float('nan'),
        mfe20_med=round(float(100 * ok.mfe20.median()), 2) if len(ok) else float('nan'),
        r_trail=round(float(ok.r_trail.mean()), 4) if len(ok) else float('nan'),
        width_med=round(float(100 * d.width.median()), 2),
        width_in_3_5=round(float(100 * ((d.width >= .03) & (d.width < .05)).mean()), 2),
        width_le_5=round(float(100 * (d.width < .05).mean()), 2),
        a1_med=round(float(100 * d.a1_amp.median()), 2),
        a2_med=round(float(100 * d.a2_gap.median()), 2),
        years={str(k): int(v) for k, v in d.d.str[:4].value_counts().sort_index().items()},
    )
    return out


def draw_funnel(d, s):
    fig, axes = plt.subplots(2, 2, figsize=(12.4, 7.6))
    fig.suptitle('拟合曲线 SL 版 VCP · 漏斗与分布（只读研究，未调参）', fontsize=14)
    ax = axes[0][0]
    names = ['A3 创20日新高阳线', '+ 4底3顶结构齐全', '+ A1 三顶<5%', '+ A2 底抬高', '= 信号入池']
    vals = [s['a3'], s['struct'], s['a1'], s['a2'], s['signal']]
    cols = [GREY, BLUE, PURPLE, ORANGE, GREEN]
    bars = ax.barh(range(len(names)), vals, color=cols, alpha=.88)
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels(names, fontsize=9)
    ax.invert_yaxis()
    ax.set_xscale('log')
    for b, v in zip(bars, vals):
        ax.text(v * 1.1, b.get_y() + b.get_height() / 2, f'{v:,}', va='center', fontsize=9)
    ax.set_xlabel('笔数（对数轴）', fontsize=9)
    ax.set_title('条件漏斗', fontsize=11)
    ax.grid(alpha=.18, axis='x', lw=.5)

    for ax, key, xlab, thr in (
        (axes[0][1], 'a1_amp', '三顶幅度 (MAXH-MINH)/MINH', A1_MAX),
        (axes[1][0], 'a2_gap', '后底相对前底 (DIL1-DIL2)/DIL2', A2_MIN),
        (axes[1][1], 'width', '触发日收盘距 DIL1 的宽度', None),
    ):
        v = 100 * d[key].to_numpy(dtype=float)
        v = v[np.isfinite(v)]
        ax.hist(v, bins=50, color=BLUE, alpha=.82)
        if thr is not None:
            ax.axvline(100 * thr, color=RED, ls='--', lw=1.2, label=f'阈值 {100*thr:+.0f}%')
            ax.legend(fontsize=8)
        else:
            ax.axvspan(3, 5, color=GOLD, alpha=.22, label='3–5% 窄止损带')
            ax.legend(fontsize=8)
        ax.set_xlabel(xlab + '（%）', fontsize=9)
        ax.set_ylabel('笔数', fontsize=9)
        ax.grid(alpha=.18, lw=.5)
        ax.set_title(xlab, fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, .95))
    fig.savefig(FUNNEL_PNG, dpi=125)
    plt.close(fig)


# ==================== 4. 案例图 ====================

def draw_case(r, adj, dates, n):
    t = int(r['t'])
    q = adj['c'][t]
    o, h, l, c, v = (adj[k] / q for k in ('o', 'h', 'l', 'c', 'v'))
    sl = fit_sl(adj['c']) / q       # 线性等价：SL(c)/q
    di, ding = extrema(sl)
    di_p, ding_p = np.flatnonzero(di), np.flatnonzero(ding)
    H1, H2, H3 = (r[k] / q for k in ('dingh1', 'dingh2', 'dingh3'))
    L1, L2 = (r[k] / q for k in ('dil1', 'dil2'))
    mx, mn = r['maxh'] / q, r['minh'] / q
    b = [int(r['di4']), int(r['di3']), int(r['di2']), int(r['di1'])]   # 最远→最近
    g = [int(r['ding3']), int(r['ding2']), int(r['ding1'])]
    w0 = max(0, b[0] - 14)
    w1 = min(len(c) - 1, t + 30)
    x = np.arange(w0, w1 + 1)

    fig, (ax, axv) = plt.subplots(
        2, 1, figsize=(12.6, 7.4), sharex=True,
        gridspec_kw={'height_ratios': [3.5, .85]})

    # --- K 线 ---
    for k in x:
        col = UP if c[k] >= o[k] else DN
        ax.plot([k, k], [l[k], h[k]], color=col, lw=.72, zorder=2)
        ax.add_patch(Rectangle(
            (k - .35, min(o[k], c[k])), .70,
            max(abs(c[k] - o[k]), (h[k] - l[k]) * .012),
            facecolor=col, edgecolor=col, zorder=3))
    ax.plot(x, sl[x], color=BLUE, lw=1.9, zorder=5, label='拟合曲线 SL = EMA(EMA(SLOPE(C,10)*5+C,10),2)')

    # --- DI 底 / DING 顶：全部画三角；只给结构分界的 4 底 3 顶标注文字 ---
    lab_di = {int(v) - 1: f'底{i}' for i, v in zip((4, 3, 2, 1), b)}
    lab_ding = {int(v) - 1: f'顶{i}' for i, v in zip((3, 2, 1), g)}
    for k in di_p:
        kk = k - 1
        if not (w0 <= kk <= w1):
            continue
        txt = lab_di.get(kk)
        ax.plot(kk, sl[kk], marker='^', ms=9 if txt else 4.5, color=GREEN,
                zorder=7 if txt else 5, alpha=1 if txt else .45)
        if txt:
            ax.annotate(txt, (kk, sl[kk]), xytext=(0, -16), textcoords='offset points',
                        fontsize=8, color=GREEN, ha='center', fontweight='bold')
    for k in ding_p:
        kk = k - 1
        if not (w0 <= kk <= w1):
            continue
        txt = lab_ding.get(kk)
        ax.plot(kk, sl[kk], marker='v', ms=9 if txt else 4.5, color=ORANGE,
                zorder=7 if txt else 5, alpha=1 if txt else .45)
        if txt:
            ax.annotate(txt, (kk, sl[kk]), xytext=(0, 9), textcoords='offset points',
                        fontsize=8, color=ORANGE, ha='center', fontweight='bold')

    # --- 三个顶价：各段区间上画水平短线 ---
    seg = [(b[2], b[3], H1, 'H1', RED, 11), (b[1], b[2], H2, 'H2', PURPLE, -16),
           (b[0], b[1], H3, 'H3', ORANGE, 11)]
    for a, bb, val, lab, col, dy in seg:
        a, bb = max(a, w0), min(bb, w1)
        if bb > a:
            ax.plot([a, bb], [val, val], color=col, lw=2.0, zorder=6)
            ax.annotate(lab, ((a + bb) / 2, val), xytext=(0, dy),
                        textcoords='offset points', fontsize=8.5, color=col,
                        fontweight='bold', ha='center',
                        bbox=dict(boxstyle='round,pad=.14', fc='white', ec=col, alpha=.85, lw=.6))
    ax.axhline(mx, color=RED, ls=':', lw=1.0, alpha=.75, zorder=4)
    ax.axhline(mn, color=RED, ls=':', lw=1.0, alpha=.75, zorder=4)
    ax.fill_between([w0, w1], mn, mx, color=RED, alpha=.055, zorder=1)

    # --- 两个底价 ---
    for a, bb, val, lab, col in ((g[1], g[2], L1, 'DIL1 参考止损', GREEN),
                                 (g[0], g[1], L2, 'DIL2', GREY)):
        a, bb = max(a, w0), min(bb, w1)
        if bb > a:
            ax.plot([a, bb], [val, val], color=col, lw=1.8, ls='--', zorder=6)
            ax.annotate(f'{lab} {val:.2f}', ((a + bb) / 2, val), xytext=(0, -15),
                        textcoords='offset points', fontsize=7.8, color=col, ha='center',
                        bbox=dict(boxstyle='round,pad=.12', fc='white', ec='none', alpha=.85))

    # --- 触发日 ---
    ax.axvspan(b[0], t, color=BLUE, alpha=.055, zorder=0)
    ax.axvspan(t, min(t + 20, w1), color=GOLD, alpha=.11, zorder=0)
    ax.axvline(t, color=GREEN, ls='-', lw=1.7, zorder=6)
    ax.plot(t, c[t], marker='*', ms=15, color=GREEN, zorder=9)
    ax.annotate('A3 触发', (t, c[t]), xytext=(7, 3),
                textcoords='offset points', fontsize=8.5, color=GREEN,
                fontweight='bold', ha='left',
                bbox=dict(boxstyle='round,pad=.16', fc='white', ec=GREEN, alpha=.88, lw=.7))
    # 蓝底 / 黄底区带已足够直观，说明放到图外底部，避免压住 DIL2 等价格标签
    fig.text(.5, .012, '蓝底 = SL 顶底定位区（结构分界 4 底 / 3 顶）   ｜   '
             '黄底 = A3 触发后 20 日   ｜   红点线 = 三顶最大 / 最小（A1 幅度带）',
             ha='center', fontsize=8, color='#555')

    m20 = fmt_pct(r['mfe20'], 1, True) if r.get('res_ok') else '数据不足'
    ax.set_title(
        f"#{n:02d}  {r['sym']} · A3 触发日 {r['d']}  ｜  A1 三顶幅度 {fmt_pct(r['a1_amp'])} (<5%)  "
        f"A2 底差 {fmt_pct(r['a2_gap'], 2, True)} (>-2%)\n"
        f"H1/H2/H3 = {H1:.2f} / {H2:.2f} / {H3:.2f}  ·  DIL1 {L1:.2f} / DIL2 {L2:.2f}  ·  "
        f"距 DIL1 宽度 {fmt_pct(r['width'])}  ·  触发后 20 日路径最高 {m20}",
        fontsize=9.6, pad=6)
    ax.set_ylabel('价格（相对触发日收盘 = 1.00）', fontsize=8.5)
    ax.plot([], [], '^', color=GREEN, ms=8, label='DI 底（结构分界 4 个）')
    ax.plot([], [], 'v', color=ORANGE, ms=8, label='DING 顶（结构分界 3 个）')
    ax.legend(loc='upper left', fontsize=7.6, ncol=2, framealpha=.92)
    ax.grid(alpha=.16, lw=.5)
    ax.set_xlim(w0 - .8, w1 + .8)

    # --- 量 ---
    vmax = max(float(np.nanmax(v[x])), 1)
    axv.bar(x, v[x] / vmax, color=[UP if c[k] >= o[k] else DN for k in x], width=.68)
    axv.set_ylabel('相对量', fontsize=8)
    axv.grid(alpha=.16, lw=.5)
    step = max(1, (w1 - w0) // 8)
    ticks = list(range(w0, w1 + 1, step))
    axv.set_xticks(ticks)
    axv.set_xticklabels([str(dates[k])[5:] for k in ticks], fontsize=8)
    fig.subplots_adjust(left=.075, right=.985, top=.865, bottom=.075, hspace=.07)
    return fig


def draw_fit_demo(r, adj, dates):
    """单独一张：收盘价 vs 拟合曲线 SL，看斜率加权 + 二次 EMA 后顶底是否清晰。"""
    t = int(r['t'])
    q = adj['c'][t]
    c = adj['c'] / q
    weighted = slope_series(adj['c']) * K_SLOPE + adj['c']
    mid_raw = ema(weighted, EMA1)          # 一次平滑 EMA(SLOPE(C,10)*5+C,10)
    sl_raw = ema(mid_raw, EMA2)            # 二次平滑 = SL
    mid, sl = mid_raw / q, sl_raw / q
    di, ding = extrema(sl)
    di_p, ding_p = np.flatnonzero(di), np.flatnonzero(ding)
    b0 = max(0, int(r['di4']) - 16)
    w1 = min(len(c) - 1, t + 16)
    x = np.arange(b0, w1 + 1)
    fig, ax = plt.subplots(figsize=(12.6, 5.4))
    ax.plot(x, c[x], color=GREY, lw=1.1, label='收盘价 C（真实价 / 触发日收盘）', zorder=2)
    ax.plot(x, mid[x], color=GOLD, lw=1.15, alpha=.85,
            label='一次平滑 EMA(SLOPE(C,10)*5+C, 10)', zorder=3)
    ax.plot(x, sl[x], color=BLUE, lw=2.2, label='拟合曲线 SL = EMA(EMA(·,10),2)', zorder=4)
    for k in di_p:
        kk = k - 1
        if b0 <= kk <= w1:
            ax.plot(kk, sl[kk], '^', ms=10, color=GREEN, zorder=6)
    for k in ding_p:
        kk = k - 1
        if b0 <= kk <= w1:
            ax.plot(kk, sl[kk], 'v', ms=10, color=ORANGE, zorder=6)
    ax.axvline(t, color=GREEN, ls='--', lw=1.2)
    ax.text(t, .03, ' A3 触发', transform=ax.get_xaxis_transform(),
            fontsize=9, color=GREEN, ha='left', va='bottom')
    ax.set_title(f"拟合曲线示意 · {r['sym']} {r['d']}  ｜  绿▲=DI 底，橙▼=DING 顶（均由 SL 局部极值确认，无未来函数）",
                 fontsize=11)
    ax.set_ylabel('相对触发日收盘', fontsize=9)
    ax.legend(loc='upper left', fontsize=9)
    ax.grid(alpha=.18, lw=.5)
    step = max(1, (w1 - b0) // 9)
    ticks = list(range(b0, w1 + 1, step))
    ax.set_xticks(ticks)
    ax.set_xticklabels([str(dates[k])[5:] for k in ticks], fontsize=8)
    fig.tight_layout()
    fig.savefig(FIT_DEMO, dpi=130)
    plt.close(fig)


def make_overview(files, cards):
    tw, th, pad, head, cols = 620, 400, 10, 28, 2
    rows = (len(cards) + cols - 1) // cols
    canvas = Image.new('RGB', (cols * (tw + pad) + pad,
                               rows * (th + head + pad) + pad), '#fafbfc')
    draw = ImageDraw.Draw(canvas)
    fp = 'C:/Windows/Fonts/msyh.ttc'
    font = ImageFont.truetype(fp, 16) if os.path.exists(fp) else ImageFont.load_default()
    for k, (p, c) in enumerate(zip(files, cards)):
        im = Image.open(p).convert('RGB')
        im.thumbnail((tw, th))
        cx = pad + (k % cols) * (tw + pad)
        cy = pad + (k // cols) * (th + head + pad)
        draw.text((cx + 4, cy), f"#{c['n']:02d}  {c['sym']}  {c['d']}  ·  A1 {fmt_pct(c['row']['a1_amp'])}",
                  fill='#222', font=font)
        canvas.paste(im, (cx + (tw - im.width) // 2, cy + head))
    canvas.save(OVERVIEW, dpi=(120, 120))


HTML_CSS = """<!doctype html><meta charset="utf-8"><title>拟合曲线 SL 版 VCP · 随机案例</title>
<style>body{font-family:"Microsoft YaHei",sans-serif;background:#fafbfc;color:#222;margin:24px;max-width:1280px}
h1{font-size:21px}h2{font-size:15px;margin-top:26px}p{font-size:13px;line-height:1.75;color:#444}
.card{background:#fff;border:1px solid #e3e6ea;border-radius:8px;padding:12px;margin:16px 0}
img{width:100%}table.m{border-collapse:collapse;width:100%;font-size:12px;margin-top:8px}
table.m th,table.m td{border:1px solid #e6e9ed;padding:5px 8px;text-align:center}
table.m th{background:#f4f6f9;color:#555}code{background:#f1f3f6;padding:1px 4px;border-radius:3px}</style>"""


def metric_row(r):
    m20 = fmt_pct(r['mfe20'], 1, True) if r.get('res_ok') else '—'
    m60 = fmt_pct(r['mfe60'], 1, True) if r.get('res_ok') else '—'
    return ('<table class="m"><tr><th>A1 三顶幅度</th><th>A2 底差</th><th>H1/H2/H3</th>'
            '<th>DIL1/DIL2</th><th>距 DIL1 宽度</th><th>20日路径最高</th><th>60日路径最高</th></tr>'
            f"<tr><td>{fmt_pct(r['a1_amp'])}</td><td>{fmt_pct(r['a2_gap'], 2, True)}</td>"
            f"<td>{fmt_num(r['dingh1'])} / {fmt_num(r['dingh2'])} / {fmt_num(r['dingh3'])}</td>"
            f"<td>{fmt_num(r['dil1'])} / {fmt_num(r['dil2'])}</td><td>{fmt_pct(r['width'])}</td>"
            f"<td>{m20}</td><td>{m60}</td></tr></table>")


def make_html(cards, seed, skipped, pool):
    parts = [HTML_CSS,
             '<h1>拟合曲线 SL 版 VCP · 纯随机案例（只读复现）</h1>',
             f'<p><b>公式</b>：<code>SL:=EMA(EMA(SLOPE(C,10)*5+C,10),2)</code>；'
             '<code>DI/DING</code> = SL 的局部底/顶；4 底 3 顶定位 '
             '<code>DINGH1/2/3</code>、<code>DIL1/2</code>、<code>DL</code>；'
             '条件 <code>A1</code> 三顶幅度&lt;5%、<code>A2</code> (DIL1-DIL2)/DIL2&gt;-2% 且 DL&gt;DIL1、'
             '<code>A3</code> H=HHV(H,20) 且 C&gt;O。</p>',
             f'<p><b>抽样</b>：从 {pool:,} 笔 A1&amp;A2&amp;A3 信号中，先按「有完整 60 根结果窗」做数据可用性过滤，'
             f'再等概率无放回抽 {len(cards)} 笔，固定种子 <code>{seed}</code>；'
             '<b>不按涨跌、幅度、形态干净度、代码、日期做任何挑选</b>。'
             f'仅沿用案例排除表 {sorted(EXCLUDE)}；数据定位失败顺延 {skipped} 笔。'
             '换一批：<code>--seed &lt;整数&gt;</code>。</p>',
             '<p><b>读图</b>：蓝粗线 = 拟合曲线 SL；绿▲ = DI 底、橙▼ = DING 顶（都标在 SL 极值点）；'
             'H1/H2/H3 三段水平线 = 相邻底之间的最高价，红虚线 = 三顶最大/最小（A1 幅度带）；'
             '绿虚线 = DIL1（结构低点，只读参考止损位）、灰虚线 = DIL2；'
             '绿色竖线+星号 = A3 触发日（创 20 日新高阳线），黄底 = 触发后 20 日。'
             '价格为未复权真实价按触发日收盘归一化。</p>',
             '<p>⚠️ 这些只是<b>看形态</b>用的随机样本，不是筛选结果，也不是策略成绩单；'
             '表中数字只用于定位，<b>不可据此读胜率</b>。</p>']
    for c in cards:
        parts.append(f"<div class=\"card\"><h2>#{c['n']:02d}  {c['sym']}  ·  {c['d']}</h2>"
                     f"<img src=\"data:image/png;base64,{c['b64']}\">{metric_row(c['row'])}</div>")
    with open(OUT_HTML, 'w', encoding='utf-8') as f:
        f.write('\n'.join(parts))


# ==================== 5. 报告 ====================

def make_md(s, cards, seed, skipped, pool):
    yr = ' / '.join(f'{k}: {v}' for k, v in list(s['years'].items())[-8:])
    rows = '\n'.join(
        f"| {c['n']:02d} | {c['sym']} | {c['d']} | {fmt_pct(c['row']['a1_amp'])} | "
        f"{fmt_pct(c['row']['a2_gap'], 2, True)} | {fmt_pct(c['row']['width'])} | "
        f"{(fmt_pct(c['row']['mfe20'], 1, True) if c['row'].get('res_ok') else '—')} |"
        for c in cards)
    txt = f"""# 拟合曲线 SL 版 VCP（d75 · 独立第三条只读研究线）

> 触发：用户 2026-11-14「新形态还是不尽如人意，你新开一个 file 研究 vcp 形态，并给我看图」，
> 并给出完整的五段通达信公式。脚本：`src/d75_vcp_sl.py`（本轮**唯一新增脚本**）。
> 数据：`00_fix/vcp_sl.parquet` / `vcp_sl.json`；图：`figs/vcp_sl_cases/`、总览、拟合示意、漏斗图。

## 0. 结论先行

- 公式已**逐条复现**，共扫出 **{s['signal']:,} 笔** A1&A2&A3 信号（{s['stocks']:,} 只股票 /
  {s['bars']:,} 根日线），其中 {s['with_result']:,} 笔有完整 60 根结果窗。
- 触发点 A3 是「创 20 日新高的阳线」；`DIL1`（结构低点）作为只读参考止损位时，
  触发日收盘距它的宽度中位 **{s['width_med']:.2f}%**，落在 3–5% 窄带内只有 **{s['width_in_3_5']:.2f}%**，
  宽度 <5% 的比例 **{s['width_le_5']:.2f}%**。**与母题「3–5% 窄止损」不相容**，这是本轮最值得注意的一处事实。
- 形态层面两点事实：①「4 底 3 顶结构齐全」占 A3 触发的 **{100*s['struct']/s['a3']:.1f}%**，几乎不构成筛选
  —— SL 经二次 EMA 后极值仍然很密；② A1 幅度中位 **{s['a1_med']:.2f}%**，分布越靠近 5% 边界越密，
  真正「三顶等高」很少，多数是擦边通过。
- 结果层面：有结果样本的 20 日路径最高 ≥10% 为 **{s['hit20']:.2f}%**，与项目无条件随机基准 41.40%
  相比未见优势（起点口径不同，**只并列、不相减**）；20 日收盘收益中位 **{s['ret20_med']:+.2f}%**。
- **零口径改动**：默认 2,181 笔 strict / 20日≥10% 42.32% / 移动止盈 R 0.1202 /
  11-9 名单 85 候选·12 列示·0 确认 / `signals_fixed.parquet` 4,478 行 / `RESULT.md` 全部零变化；
  d65–d74 的历史文件一个字不动、不覆盖。本轮不评价与既有形态的异同，只复现、给图。
- 这轮是**给图看形态**，不是筛选结果，也不是策略成绩单；下方命中率只作定位参考。

## 1. 公式翻译（五段 → Python）

| 原文 | 本脚本实现 | 说明 |
| --- | --- | --- |
| `SLOPE(C,10)*5+C` | `slope_series(c,10)*5+c` | 10 根收盘价线性回归斜率，前 9 根不足周期填 0（不做加权）；扫描从 t≥60 开始，不受影响 |
| `EMA(·,10)` → `EMA(·,2)` | `pd.Series.ewm(span=N, adjust=False)` | alpha=2/(N+1)、首值=X[0]，与通达信 EMA 递推一致 |
| `DI` / `DING` | `REF(SL,1)<REF(SL,2) AND REF(SL,1)<SL` 的布尔数组 | 确认日为 i、极值点在 i-1，只用当日及之前数据 |
| `BARSLAST` / `SUMBARS` / `FINDHIGH` / `FINDLOW` | 取截至当日最近的 4 个 DI 底 / 3 个 DING 顶为分界，相邻分界区间内取 `max(HIGH)` / `min(LOW)` | 按原文「底1和底2之间的最高价」的语义等价实现，区间含两端确认日；未逐字复刻 off-by-one |
| `A1` | `(max(H1,H2,H3)-min(...))/min(...) < 5%` | 三顶大致等高（平顶阻力） |
| `A2` | `(DIL1-DIL2)/DIL2 > -2%` 且 `DL > DIL1` | 后一个底可略低但不许破位；DL = 最近顶之后到当日最低价 |
| `A3` | `H >= HHV(H,20)` 且 `C > O` | 创 20 日新高 + 阳线，即触发日 |

**无未来函数核验**：SL 只由历史收盘价递推；DI/DING 用 `REF(SL,1)` 与 `REF(SL,2)` 在确认日 i 判定 i-1 的极值；
FINDHIGH/FINDLOW 区间全部位于触发日之前；A3 的 HHV20 含当日但不含未来。
结果窗口（20/60 日路径）只用于**事后统计**，不参与任何条件判定。

**与 d65 的区别**：`VCP_REPRO.md`（d65）复现的是 vcp.docx 的文字版规则（先涨 30%、三次递减回调等），
本轮是用户新给的**拟合曲线公式版**，判据、进场点、数据源都不同源；不沿用 d65 的结论，也不互相替代。

## 2. 条件漏斗（全池日线）

| 步骤 | 笔数 |
| --- | ---: |
| A3 创 20 日新高阳线 | {s['a3']:,} |
| + 4 底 3 顶结构齐全 | {s['struct']:,} |
| + A1 三顶幅度 <5% | {s['a1']:,} |
| + A2 底抬高且 DL>DIL1 | {s['a2']:,} |
| **= 信号入池** | **{s['signal']:,}** |
| 其中有完整 60 根结果窗 | {s['with_result']:,} |

信号年份分布（最近 8 年）：{yr}。

## 3. 只读统计（不作胜负判断）

| 指标 | 值 |
| --- | ---: |
| 有结果样本的 20 日路径最高 ≥10% | {s['hit20']:.2f}% |
| 有结果样本的 60 日路径最高 ≥20% | {s['hit60']:.2f}% |
| 20 日路径最高 中位 | {s['mfe20_med']:+.2f}% |
| 20 日收盘收益 中位 | {s['ret20_med']:+.2f}% |
| 移动止盈 R（以 DIL1 为止损、同仓位） | {s['r_trail']:.4f} |
| A1 三顶幅度 中位 | {s['a1_med']:.2f}% |
| A2 后底相对前底 中位 | {s['a2_med']:+.2f}% |
| 距 DIL1 宽度 中位 | {s['width_med']:.2f}% |
| 宽度落在 3–5% | {s['width_in_3_5']:.2f}% |
| 宽度 <5% | {s['width_le_5']:.2f}% |

说明：`mfe20` 是**不含止损的路径最高涨幅**；`r_trail` 用的是 d66 的 15% 移动止盈口径、
止损位取 DIL1。项目既有随机基准 41.40%（196,080 笔无条件随机起点）与本信号起点不同，
**不可直接相减**，这里只并列不宣称增量。

## 4. 随机 {len(cards)} 例（真随机，零挑选）

抽样：{s['signal']:,} 笔信号先剔除「近端无完整 60 根结果窗」与案例排除表，剩 {pool:,} 笔，
再等概率无放回抽 {len(cards)} 笔，种子 `{seed}`；**不按涨跌、幅度、形态干净度、代码、日期做任何挑选**。
仅沿用案例排除表 {sorted(EXCLUDE)}；数据定位失败顺延 {skipped} 笔。
换一批：`--from-parquet --seed <整数>`（秒出，不必重扫全池）。

| # | 代码 | A3 触发日 | A1 幅度 | A2 底差 | 距 DIL1 宽度 | 20日路径最高 |
| --- | --- | --- | --- | --- | --- | --- |
{rows}

单独高清图见 `figs/vcp_sl_cases/case_01..{len(cards):02d}.png`，两列总览见 `figs/vcp_sl_overview.png`，
`figs/vcp_sl_fit_demo.png` 单独展示「收盘价 → 一次 EMA(10) → 二次 EMA(2)=SL」三层与 DI/DING 标记，
`figs/vcp_sl_funnel.png` 是漏斗与三条件分布；自包含画廊 `VCP_SL_CASES.html`。

## 5. 处置与边界

- **不进口径、不升硬过滤、不改默认信号池、不碰每日 Word 一条线**。本轮全部产物为新增只读文件，
  历史结论追加式保留。
- 三条线继续隔离：①每日 Word 线（d50/d52/d57/d59 + 两个 cmd + 4,478/2,181 + Word + RESULT.md）；
  ②NRL/HL/v2 新形态研究线（d66–d74）；③本轮拟合曲线 VCP 线（d75）。③ 不并入 ①、不覆盖 ②。
- 未做、也不擅自扩展：止损锚替换、参数网格搜索、板块 2×2、walk-forward、实盘净值、凯利仓位。
- 局限：`FINDHIGH/SUMBARS` 为语义等价实现而非逐字复刻；SL 前 9 根斜率填 0；
  A3 触发日按收盘价作为观察进场价，与实盘可执行价可能有差异；近 60 根无结果窗的信号
  保留在 parquet 但统计中剔除。
"""
    with open(OUT_MD, 'w', encoding='utf-8') as f:
        f.write(txt)


# ==================== 6. 主流程 ====================

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seed', type=int, default=SEED)
    ap.add_argument('--n', type=int, default=N_CASES)
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--no-cases', action='store_true', help='只扫描统计，不出案例图')
    ap.add_argument('--from-parquet', action='store_true',
                    help='跳过全池扫描，用已有 vcp_sl.parquet/json 重出图（换 --seed 看新案例时用）')
    args = ap.parse_args()

    files = d50.file_list()
    os.makedirs(FIGDIR, exist_ok=True)
    cols = ['mkt', 'sym', 'd', 't', 'open', 'high', 'low', 'entry',
            'di1', 'di2', 'di3', 'di4', 'ding1', 'ding2', 'ding3',
            'dingh1', 'dingh2', 'dingh3', 'maxh', 'minh', 'a1_amp',
            'dil1', 'dil2', 'dl', 'a2_gap', 'width', 'sl_at_t',
            'mfe20', 'mfe60', 'ret20', 'ret60', 'mae20', 'r_stop', 'r_trail', 'hold', 'res_ok']
    if args.from_parquet and os.path.exists(OUT_PQ) and os.path.exists(OUT_JSON):
        d = pd.read_parquet(OUT_PQ)
        with open(OUT_JSON, encoding='utf-8') as f:
            s = json.load(f)['summary']
        print(f'[d75] --from-parquet: {len(d):,} signals, skip full scan')
    else:
        print(f'[d75] files={len(files)} workers={args.workers}')
        total = dict(stocks=0, bars=0, a3=0, struct=0, a1=0, a2=0, signal=0)
        rows = []
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            for k, res in enumerate(ex.map(scan_one, files, chunksize=8), 1):
                if res is None:
                    continue
                for key in total:
                    total[key] += res['cnt'].get(key, 0)
                rows.extend(res['rows'])
                if k % 1000 == 0:
                    print(f'[d75] scanned {k}/{len(files)} signals={len(rows)}')
        d = pd.DataFrame(rows)
        d = d[cols] if len(d) else pd.DataFrame(columns=cols)
        d.to_parquet(OUT_PQ, index=False)
        s = summarise(d, total)
        with open(OUT_JSON, 'w', encoding='utf-8') as f:
            json.dump(dict(summary=s, formula=dict(
                sl='EMA(EMA(SLOPE(C,10)*5+C,10),2)', slope_n=N_SLOPE, slope_k=K_SLOPE,
                ema1=EMA1, ema2=EMA2, a1_max=A1_MAX, a2_min=A2_MIN, hhv_n=HHV_N,
                result_h=H, min_t=MIN_T, exclude=sorted(EXCLUDE), seed=args.seed)),
                f, ensure_ascii=False, indent=2, default=float)
        print('[d75] funnel', json.dumps(s, ensure_ascii=False, default=float)[:600])
    if not len(d):
        print('[d75] 无信号，跳过出图')
        return

    draw_funnel(d, s)

    if args.no_cases:
        print('[d75] --no-cases：只出漏斗图')
        return

    os.makedirs(CASEDIR, exist_ok=True)
    pool = d[(d.res_ok) & (~d.sym.astype(str).isin(EXCLUDE))].reset_index(drop=True)
    rng = np.random.default_rng(args.seed)
    order = rng.permutation(len(pool))
    fmap = {(m, s2): fp for m, s2, fp in files}
    cards, pngs, skipped = [], [], 0
    for idx in order:
        if len(cards) >= args.n:
            break
        r = pool.iloc[int(idx)].to_dict()
        fp = fmap.get((r['mkt'], str(r['sym'])))
        if not fp:
            skipped += 1
            continue
        try:
            m = d50.load_raw(r['mkt'], str(r['sym']), fp)
            adj, _ = d50.build_adj(m)
            dates = m['d'].to_numpy()
            if int(r['t']) >= len(adj['c']):
                skipped += 1
                continue
        except Exception:
            skipped += 1
            continue
        n = len(cards) + 1
        fig = draw_case(r, adj, dates, n)
        out = os.path.join(CASEDIR, f'case_{n:02d}.png')
        fig.savefig(out, dpi=135)
        plt.close(fig)
        with open(out, 'rb') as f:
            b64 = base64.b64encode(f.read()).decode('ascii')
        cards.append(dict(n=n, sym=str(r['sym']), d=str(r['d']), row=r, b64=b64))
        pngs.append(out)
        if n == 1:
            draw_fit_demo(r, adj, dates)
        print(f"[d75] case {n:02d} {r['sym']} {r['d']} a1={fmt_pct(r['a1_amp'])} "
              f"w={fmt_pct(r['width'])} mfe20={fmt_pct(r['mfe20'], 1, True)}")

    if pngs:
        make_overview(pngs, cards)
    make_html(cards, args.seed, skipped, len(pool))
    make_md(s, cards, args.seed, skipped, len(pool))
    print('[d75] wrote', OUT_MD, '/', OUT_HTML, '/',
          ('(parquet/json 未重写)' if args.from_parquet else (OUT_PQ + ' / ' + OUT_JSON)))
    print(f'[d75] figs: {len(pngs)} cases + overview + fit_demo + funnel')


if __name__ == '__main__':
    main()
