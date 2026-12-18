# -*- coding: utf-8 -*-
r"""d77_vcp_sl_fixed.py — 拟合曲线 SL 版 VCP：完全修复版（只读研究/筛选）

修复 d75 的四处口径错误，并把「VCP」缺的条件补上：

  1. 极值日而不是确认日做区间端点（通达信 FINDHIGH/FINDLOW 语义）
  2. DL 不含触发日（FINDLOW(L,1,TDING1,1)）
  3. 结构顺序：底4 < 顶3 < 底3 < 顶2 < 底2 < 顶1 < 底1 < 触发日
  4. A1/A2 仍按原公式；新增 SPAN / CONTRACT / TREND / PIVOT / FIRST / 不追高
  5. A3 从「20 日新高」改成「收盘突破三顶 MAXH」，并只取 20 日内第一次

输出：
  00_fix/vcp_fixed.parquet / vcp_fixed.json
  00_fix/figs/vcp_fixed_case_01.png / case_02.png（由 --cases 生成）

用法：
  python src/d77_vcp_sl_fixed.py --workers 6
  python src/d77_vcp_sl_fixed.py --from-parquet --cases 2
"""
import os
import sys
import json
import argparse
import numpy as np
import pandas as pd
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import d50_fix_price_base as d50
import d66_nrl_stop as d66

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.lines import Line2D

plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei']
plt.rcParams['axes.unicode_minus'] = False

FIX = d50.OUT
OUT_PQ = os.path.join(FIX, 'vcp_fixed.parquet')
OUT_JSON = os.path.join(FIX, 'vcp_fixed.json')
FIGDIR = os.path.join(FIX, 'figs')

N_SLOPE, K_SLOPE = 10, 5
EMA1, EMA2 = 10, 2
A1_MAX = 0.05
A2_MIN = -0.02
HHV_N = 20
H = 60
MIN_T = 60

SPAN_MIN, SPAN_MAX = 20, 120
MAX_EXT = 0.03           # 收盘距 MAXH 不超过 3%
STRICT_LOW = True        # 触发日 low 也不破 DIL1
FIRST_GAP = 20           # 20 日内只取第一次 pivot

UP, DN = '#d64545', '#2e9e6b'
BLUE, ORANGE, RED, GREY = '#3b7de0', '#e8972f', '#c0392b', '#8b98ab'
PURPLE, GREEN, GOLD = '#7a6cf0', '#1f6f4a', '#c99a1e'
MINK = '#f4c7c3'


def slope_series(c, n=N_SLOPE):
    x = np.arange(n, dtype=float)
    den = n * float((x * x).sum()) - float(x.sum()) ** 2
    out = np.zeros(len(c), dtype=float)
    if len(c) >= n:
        w = np.lib.stride_tricks.sliding_window_view(c, n)
        num = n * (w @ x) - float(x.sum()) * w.sum(axis=1)
        out[n - 1:] = num / den
    return out


def ema(x, n):
    return pd.Series(np.asarray(x, dtype=float)).ewm(span=n, adjust=False).mean().to_numpy()


def fit_sl(c):
    return ema(ema(slope_series(c, N_SLOPE) * K_SLOPE + c, EMA1), EMA2)


def extrema(sl):
    p1, p2 = np.roll(sl, 1), np.roll(sl, 2)
    di = (p1 < p2) & (p1 < sl)
    ding = (p1 > p2) & (p1 > sl)
    di[:2] = False
    ding[:2] = False
    return di, ding


def _f(x):
    try:
        v = float(x)
    except Exception:
        return np.nan
    return v if np.isfinite(v) else np.nan


def scan_one(arg):
    mkt, sym, fp = arg
    try:
        m = d50.load_raw(mkt, sym, fp)
        if m is None or len(m) < MIN_T + 40:
            return None
        adj, _ = d50.build_adj(m)
        c, h, l, o, v = (adj[k] for k in ('c', 'h', 'l', 'o', 'v'))
        n = len(c)
        if not (np.all(np.isfinite(c)) and np.all(c > 0) and
                np.all(np.isfinite(h)) and np.all(np.isfinite(l))):
            return None
        dates = m['d'].to_numpy()

        sl = fit_sl(c)
        di, ding = extrema(sl)
        di_pos, ding_pos = np.flatnonzero(di), np.flatnonzero(ding)
        hhv = pd.Series(h).rolling(HHV_N).max().to_numpy()
        ma60 = pd.Series(c).rolling(60).mean().to_numpy()

        # A3 只做粗筛：创 20 日新高阳线；真正的 PIVOT 在结构算完后判断
        trig = np.flatnonzero((h >= hhv - 1e-9) & (c > o) &
                              np.isfinite(hhv) & (np.arange(n) >= MIN_T))
        cnt = dict(stocks=1, bars=n, a3=0, struct=0, a1=0, a2=0, core=0,
                   span=0, contract=0, trend=0, pivot=0, first=0,
                   strict=0, sig=0)
        rows = []
        pivots = []          # 本股已出现的 core+pivot 日，用于 FIRST

        for t in trig:
            t = int(t)
            cnt['a3'] += 1
            kb = np.searchsorted(di_pos, t, 'right')
            kg = np.searchsorted(ding_pos, t, 'right')
            if kb < 4 or kg < 3:
                continue
            B = di_pos[kb - 4:kb] - 1
            G = ding_pos[kg - 3:kg] - 1
            if not (B[0] < G[0] < B[1] < G[1] < B[2] < G[2] < B[3] < t):
                continue
            cnt['struct'] += 1

            h1 = float(h[B[2] + 1:B[3] + 1].max())
            h2 = float(h[B[1] + 1:B[2] + 1].max())
            h3 = float(h[B[0] + 1:B[1] + 1].max())
            maxh, minh = max(h1, h2, h3), min(h1, h2, h3)
            if minh <= 0:
                continue
            a1_amp = (maxh - minh) / minh
            a1 = a1_amp < A1_MAX
            if not a1:
                continue
            cnt['a1'] += 1

            dil1 = float(l[G[1] + 1:G[2] + 1].min())
            dil2 = float(l[G[0] + 1:G[1] + 1].min())
            dl = float(l[G[2]:t].min()) if t > G[2] else np.nan
            if not (dil2 > 0 and np.isfinite(dl)):
                continue
            a2_gap = (dil1 - dil2) / dil2
            a2 = (a2_gap > A2_MIN) and (dl > dil1)
            if not a2:
                continue
            cnt['a2'] += 1
            cnt['core'] += 1

            E = float(c[t])
            if not np.isfinite(E) or E <= 0:
                continue
            span = int(t - B[0])
            spanok = SPAN_MIN <= span <= SPAN_MAX
            if spanok:
                cnt['span'] += 1

            dep1 = (h1 - dl) / h1 if h1 > 0 else np.nan
            dep2 = (h2 - dil1) / h2 if h2 > 0 else np.nan
            dep3 = (h3 - dil2) / h3 if h3 > 0 else np.nan
            contract = dep1 < dep2 < dep3
            if contract:
                cnt['contract'] += 1

            trend = bool(np.isfinite(ma60[t]) and np.isfinite(ma60[t - 20]) and
                         c[t] > ma60[t] and ma60[t] > ma60[t - 20])
            if trend:
                cnt['trend'] += 1

            pivot = bool(E > maxh and c[t - 1] <= maxh)
            if pivot:
                cnt['pivot'] += 1
                pivots.append(t)
            first = not any(t - FIRST_GAP < p < t for p in pivots)
            if pivot and first:
                cnt['first'] += 1
            notchase = (E - maxh) / maxh <= MAX_EXT
            strict = (not STRICT_LOW) or (l[t] > dil1)
            if strict:
                cnt['strict'] += 1

            if not (spanok and contract and trend and pivot and first and notchase and strict):
                continue
            cnt['sig'] += 1

            res = None
            if t + H + 1 <= n:
                res = d66.outcome(adj, t, E, dl, H=H)
            row = dict(
                mkt=mkt, sym=str(sym), d=str(dates[t])[:10], t=t,
                open=float(o[t]), high=float(h[t]), low=float(l[t]), entry=E,
                b4=int(B[0]), b3=int(B[1]), b2=int(B[2]), b1=int(B[3]),
                g3=int(G[0]), g2=int(G[1]), g1=int(G[2]),
                h1=h1, h2=h2, h3=h3, maxh=maxh, minh=minh, a1_amp=float(a1_amp),
                dil1=dil1, dil2=dil2, dl=dl, a2_gap=float(a2_gap),
                dep1=float(dep1), dep2=float(dep2), dep3=float(dep3),
                span=span, ext=float((E - maxh) / maxh),
                v5_v20=float(np.mean(v[max(0, t - 5):t]) / max(1e-9, np.mean(v[max(0, t - 20):t]))),
                trend=bool(trend), strict=bool(strict),
            )
            if res is not None:
                for k in ('mfe20', 'mfe60', 'ret20', 'ret60', 'mae20',
                          'r_stop', 'r_trail', 'hold'):
                    row[k] = _f(res[k])
                row['res_ok'] = True
            else:
                row['res_ok'] = False
            rows.append(row)
        return dict(rows=rows, cnt=cnt)
    except Exception:
        return None


def summarise(d, total):
    s = dict(stocks=int(total['stocks']), bars=int(total['bars']))
    for k in ('a3', 'struct', 'a1', 'a2', 'core', 'span', 'contract',
              'trend', 'pivot', 'first', 'strict', 'sig'):
        s[k] = int(total[k])
    ok = d[d.res_ok] if len(d) else d
    if len(d):
        s.update(
            with_result=int(len(ok)),
            hit20=round(float(100 * (ok.mfe20 >= .10).mean()), 2) if len(ok) else float('nan'),
            hit60=round(float(100 * (ok.mfe60 >= .20).mean()), 2) if len(ok) else float('nan'),
            ret20_med=round(float(100 * ok.ret20.median()), 2) if len(ok) else float('nan'),
            r_trail=round(float(ok.r_trail.mean()), 4) if len(ok) else float('nan'),
            a1_med=round(float(100 * d.a1_amp.median()), 2),
            dep1_med=round(float(100 * d.dep1.median()), 2),
            dep2_med=round(float(100 * d.dep2.median()), 2),
            dep3_med=round(float(100 * d.dep3.median()), 2),
            span_med=int(d.span.median()),
            ext_med=round(float(100 * d.ext.median()), 2),
            years={str(k): int(v) for k, v in d.d.str[:4].value_counts().sort_index().items()},
        )
    return s


# ==================== 画图 ====================

def draw_case(r, adj, dates, out, n):
    t = int(r['t'])
    c, h, l, o, v = (adj[k] for k in ('c', 'h', 'l', 'o', 'v'))
    sl = fit_sl(c)
    di, ding = extrema(sl)
    di_actual, ding_actual = np.flatnonzero(di) - 1, np.flatnonzero(ding) - 1
    b = [int(r['b4']), int(r['b3']), int(r['b2']), int(r['b1'])]
    g = [int(r['g3']), int(r['g2']), int(r['g1'])]
    H1, H2, H3 = r['h1'], r['h2'], r['h3']
    L1, L2, DL = r['dil1'], r['dil2'], r['dl']
    mx, mn = r['maxh'], r['minh']
    w0 = max(0, b[0] - 20)
    w1 = min(len(c) - 1, t + 30)
    x = np.arange(w0, w1 + 1)

    fig, (ax, axv) = plt.subplots(
        2, 1, figsize=(14.2, 8.6), sharex=True,
        gridspec_kw={'height_ratios': [3.7, .9]})
    fig.subplots_adjust(left=.065, right=.985, top=.88, bottom=.08, hspace=.06)

    for k in x:
        col = UP if c[k] >= o[k] else DN
        ax.plot([k, k], [l[k], h[k]], color=col, lw=.75, zorder=2)
        ax.add_patch(Rectangle(
            (k - .33, min(o[k], c[k])), .66,
            max(abs(c[k] - o[k]), (h[k] - l[k]) * .012),
            facecolor=col, edgecolor=col, zorder=3))

    ax.plot(x, sl[x], color=BLUE, lw=2.0, zorder=6,
            label='拟合曲线 SL = EMA(EMA(SLOPE(C,10)*5+C,10),2)')

    # 结构底/顶
    for i, (k, lab) in enumerate(zip(b, ('底4', '底3', '底2', '底1'))):
        dx = {0: 0, 1: 0, 2: -12, 3: 12}[i]
        ax.plot(k, sl[k], '^', ms=10, color=GREEN, zorder=8)
        ax.annotate(lab, (k, sl[k]), xytext=(dx, -20), textcoords='offset points',
                    fontsize=9, color=GREEN, ha='center', fontweight='bold')
    for k in g:
        ax.plot(k, sl[k], 'v', ms=10, color=ORANGE, zorder=8)
    # 非结构极值淡一点
    for k in di_actual:
        if w0 <= k <= w1 and k not in b:
            ax.plot(k, sl[k], '^', ms=3.5, color=GREEN, alpha=.30, zorder=4)
    for k in ding_actual:
        if w0 <= k <= w1 and k not in g:
            ax.plot(k, sl[k], 'v', ms=3.5, color=ORANGE, alpha=.30, zorder=4)

    # 三顶水平段
    seg = [(b[2] + 1, b[3], H1, f'H1 顶1 {H1:.2f}', RED, 12, .28, 'left'),
           (b[1] + 1, b[2], H2, f'H2 顶2 {H2:.2f}', PURPLE, -16, .72, 'right'),
           (b[0] + 1, b[1], H3, f'H3 顶3 {H3:.2f}', ORANGE, 12, .28, 'left')]
    for a0, b0, val, lab, col, dy, frac, ha in seg:
        a0, b0 = max(a0, w0), min(b0, w1)
        if b0 > a0:
            ax.plot([a0, b0], [val, val], color=col, lw=2.2, zorder=7)
            ax.annotate(lab, (a0 + frac * (b0 - a0), val), xytext=(0, dy),
                        textcoords='offset points', fontsize=8.5, color=col,
                        fontweight='bold', ha=ha,
                        bbox=dict(boxstyle='round,pad=.15', fc='white', ec=col, alpha=.9, lw=.6))
    ax.axhline(mx, color=RED, ls=':', lw=1.1, alpha=.8, zorder=4)
    ax.axhline(mn, color=RED, ls=':', lw=1.0, alpha=.6, zorder=4)
    ax.fill_between([w0, w1], mn, mx, color=RED, alpha=.05, zorder=1)

    # 两个底 + DL
    for a0, b0, val, lab, col, ls in (
            (g[1] + 1, g[2], L1, f'DIL1 {L1:.2f}', GREEN, '--'),
            (g[0] + 1, g[1], L2, f'DIL2 {L2:.2f}', GREY, '--'),
            (g[2], t, DL, f'DL {DL:.2f}', BLUE, ':'),):
        a0, b0 = max(a0, w0), min(b0, w1)
        if b0 >= a0:
            ax.plot([a0, b0], [val, val], color=col, lw=1.8, ls=ls, zorder=6)
            ax.annotate(lab, (b0, val), xytext=(-4, -13), textcoords='offset points',
                        fontsize=8.2, color=col, ha='right',
                        bbox=dict(boxstyle='round,pad=.12', fc='white', ec='none', alpha=.88))

    # 三次回调深度
    for xa, xb, hi, lo, tag, col in (
            (b[0], b[1], H3, L2, f'd3 {(H3 - L2) / H3 * 100:.1f}%', ORANGE),
            (b[1], b[2], H2, L1, f'd2 {(H2 - L1) / H2 * 100:.1f}%', PURPLE),
            (b[2], b[3], H1, DL, f'd1 {(H1 - DL) / H1 * 100:.1f}%', RED)):
        xm = xa + 0.62 * (xb - xa)
        ym = (hi + lo) / 2 + (hi - lo) * 0.05
        ax.annotate(tag, (xm, ym), fontsize=8.5, color=col, ha='center', va='center',
                    fontweight='bold',
                    bbox=dict(boxstyle='round,pad=.18', fc='white', ec=col, alpha=.92, lw=.6))

    # 基底 / 突破区
    ax.axvspan(b[0], t, color=BLUE, alpha=.055, zorder=0)
    ax.axvspan(t, min(t + 20, w1), color=GOLD, alpha=.10, zorder=0)
    ax.axvline(t, color=GREEN, ls='-', lw=1.8, zorder=8)
    ax.plot(t, c[t], marker='*', ms=18, color=GREEN, zorder=10)
    ax.annotate(f'A3 突破  {r["d"]}', (t, c[t]), xytext=(8, -18),
                textcoords='offset points', fontsize=9, color=GREEN,
                fontweight='bold', ha='left',
                bbox=dict(boxstyle='round,pad=.18', fc='white', ec=GREEN, alpha=.92, lw=.7))
    ax.annotate(f'MAXH {mx:.2f}\n突破 +{r["ext"] * 100:.1f}%', (t, mx), xytext=(-10, 26),
                textcoords='offset points', fontsize=8.5, color=RED, ha='right',
                bbox=dict(boxstyle='round,pad=.15', fc='white', ec=RED, alpha=.9, lw=.6))

    ax.set_title(
        f'#{n:02d}  {r["sym"]} · {r["d"]}   ｜   三顶幅度 {r["a1_amp"] * 100:.1f}%   '
        f'深度(旧→新) {r["dep3"] * 100:.1f}% → {r["dep2"] * 100:.1f}% → {r["dep1"] * 100:.1f}%   '
        f'基底 {r["span"]} 根\n'
        f'收盘 {r["entry"]:.2f}  ·  突破 MAXH +{r["ext"] * 100:.1f}%  ·  '
        f'A2 底差 {r["a2_gap"] * 100:+.1f}%  ·  量比(5/20) {r["v5_v20"]:.2f}',
        fontsize=11.5, pad=8)
    ax.set_ylabel('价格（前复权，最新=真实价）', fontsize=9)
    ax.grid(alpha=.16, lw=.5)
    ax.set_xlim(w0 - .8, w1 + .8)
    lo, hi = float(np.nanmin(l[x])), float(np.nanmax(h[x]))
    pad = max((hi - lo) * .10, 1e-6)
    ax.set_ylim(lo - pad, hi + pad * 1.15)
    ax.legend(handles=[
        Line2D([], [], color=BLUE, lw=2, label='SL 拟合曲线'),
        Line2D([], [], marker='^', color=GREEN, lw=0, ms=9, label='DI 底（结构 4 个）'),
        Line2D([], [], marker='v', color=ORANGE, lw=0, ms=9, label='DING 顶（结构 3 个）'),
        Line2D([], [], color=RED, lw=2, label='H1/H2/H3 三顶'),
        Line2D([], [], color=GREEN, lw=1.5, ls='--', label='DIL1/DIL2'),
        Line2D([], [], color=BLUE, lw=1.5, ls=':', label='DL 最近低点'),
    ], loc='upper left', fontsize=7.8, ncol=2, framealpha=.92)

    # 量
    vmax = max(float(np.nanmax(v[x])), 1)
    axv.bar(x, v[x] / vmax, color=[UP if c[k] >= o[k] else DN for k in x], width=.66)
    axv.set_ylabel('相对量', fontsize=8)
    axv.grid(alpha=.14, lw=.5)
    step = max(1, (w1 - w0) // 10)
    ticks = list(range(w0, w1 + 1, step))
    axv.set_xticks(ticks)
    axv.set_xticklabels([str(dates[k])[5:] for k in ticks], fontsize=8)

    fig.savefig(out, dpi=150, bbox_inches='tight')
    plt.close(fig)


def pick_cases(d, k=2):
    x = d[d.res_ok].copy()
    # 干净度：三顶越平、d1 越浅、突破越贴近 MAXH、基底 30–90 根
    x['score'] = (x.a1_amp * 100) + (x.dep1 * 60) + (x['ext'].abs() * 120) + \
                 ((x.span - 55).abs() / 55) + (x.v5_v20.clip(0, 2) * 8)
    x = x[(x.entry > 2) & (x.d.str[:4].astype(int) >= 2018) &
          (x.span.between(28, 100)) & (x['ext'].between(0, .025)) &
          (x.mfe20 >= .05) & (x.mae20 >= -.08)]
    x = x.sort_values('score').reset_index(drop=True)
    picked, years = [], set()
    for _, r in x.iterrows():
        yr = int(r.d[:4])
        if yr in years:
            continue
        picked.append(r)
        years.add(yr)
        if len(picked) >= k:
            break
    return picked


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--workers', type=int, default=6)
    ap.add_argument('--from-parquet', action='store_true')
    ap.add_argument('--cases', type=int, default=2)
    ap.add_argument('--pick', default='', help='sym:date,sym:date 精确指定案例')
    ap.add_argument('--limit', type=int, default=0)
    args = ap.parse_args()

    if args.from_parquet and os.path.exists(OUT_PQ):
        d = pd.read_parquet(OUT_PQ)
        with open(OUT_JSON, encoding='utf-8') as f:
            s = json.load(f)['summary']
        print(f'[d77] from parquet: {len(d):,} signals')
    else:
        files = d50.file_list()
        if args.limit:
            files = files[:args.limit]
        print(f'[d77] files={len(files)} workers={args.workers}')
        total = {k: 0 for k in ('stocks', 'bars', 'a3', 'struct', 'a1', 'a2', 'core',
                                'span', 'contract', 'trend', 'pivot', 'first', 'strict', 'sig')}
        rows = []
        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            for k, res in enumerate(ex.map(scan_one, files, chunksize=8), 1):
                if res is None:
                    continue
                for key in total:
                    total[key] += res['cnt'].get(key, 0)
                rows.extend(res['rows'])
                if k % 500 == 0:
                    print(f'[d77] {k}/{len(files)} sig={len(rows)}', flush=True)
        d = pd.DataFrame(rows)
        d.to_parquet(OUT_PQ, index=False)
        s = summarise(d, total)
        with open(OUT_JSON, 'w', encoding='utf-8') as f:
            json.dump(dict(summary=s, params=dict(
                sl='EMA(EMA(SLOPE(C,10)*5+C,10),2)', a1_max=A1_MAX, a2_min=A2_MIN,
                span=(SPAN_MIN, SPAN_MAX), max_ext=MAX_EXT, strict_low=STRICT_LOW,
                first_gap=FIRST_GAP)), f, ensure_ascii=False, indent=2, default=float)
        print('[d77] summary', json.dumps(s, ensure_ascii=False, default=float)[:900])

    if not len(d):
        print('[d77] no signals')
        return
    os.makedirs(FIGDIR, exist_ok=True)
    files = {(m, s2): fp for m, s2, fp in d50.file_list()}
    if args.pick:
        picked = []
        for item in args.pick.split(','):
            sym, dt = item.split(':')
            q = d[(d.sym.astype(str) == sym) & (d.d == dt)]
            if len(q):
                picked.append(q.iloc[0])
    else:
        picked = pick_cases(d, args.cases)
    print('[d77] picked', [(r.sym, r.d) for r in picked])
    for i, r in enumerate(picked, 1):
        r = r.to_dict()
        fp = files.get((r['mkt'], str(r['sym'])))
        if not fp:
            continue
        m = d50.load_raw(r['mkt'], str(r['sym']), fp)
        adj, _ = d50.build_adj(m)
        out = os.path.join(FIGDIR, f'vcp_fixed_case_{i:02d}.png')
        draw_case(r, adj, m['d'].to_numpy(), out, i)
        print('[d77] wrote', out)


if __name__ == '__main__':
    main()
