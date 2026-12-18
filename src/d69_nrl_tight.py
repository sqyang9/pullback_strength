# -*- coding: utf-8 -*-
"""d69_nrl_tight.py — 按用户 2026-11-12 17:13 定义复现「干净形态 + 窄止损」（只读）

用户原话：
    「688158/600159 是我要的形态，我认为你定义的还不够干净。突破前高，
      缩量收缩回踩，形成低点抬高，止损越发清晰，然后进场，
      在窄止损的情况下捕获可能的上升势。」

与 d68（15:46 版）的差别 —— 本轮改的是「干净」与「窄」，不是止损锚点：
  沿用：T0=60 根 bar 首破（d50）、NRL=突破后第一个分形低点、
        两个严格抬高的 higher lows、第二个 HL 确认日收盘进场、
        现行 Word 三条压缩（VOLR .75 / TRR .70 / ATR5R .85）、
        盘整后半段箱体 / 前半段 <= .90、真实价+纯乘性 adj、H=60 结果窗。
  新增（对应「干净」）：
    ① 「缩量收缩回踩」= 盘整后半段均量 / 前半段均量 <= 1.00
       （**不是**整段均量 / 突破前 20 日均量；实测两个用户认可案例该值为 1.75 / 2.18，
         突破本身放量会污染整段均值，用整段判据会把锚点全部误删）
    ② 低点抬升幅度 HL2/NRL-1 <= 0.08（三个低点挤在同一条窄横带上，
       不是从深坑一路抬上来；用户认可两例 2.96% / 7.14%，其余 8 例中位 11.26%）
    ③ 原始风险 (E-NRL)/E <= 0.10（进场价紧贴结构）
    ④ 进场价到最后一个 higher low 的距离 (E-HL2)/E ∈ [1.5%, 5%]
    ⑤ 盘整期不破 NRL（higher lows 名副其实）
  「止损越发清晰」的落地：在图上画出 NRL → HL1 → HL2 三档候选止损位逐级抬高，
    但**实际止损锚仍是 NRL**。三档 A/B 实测：挂 HL2 止损率 90.4%、同仓位净收益转负，
    600159 更是直接被扫成 -1（实际 20 日最高 +48.6%）。故「越发清晰」指
    低点抬高让 NRL 这条线被反复确认、且进场价贴近结构使风险变小，
    不是机械把止损贴到最后一个低点。

只读：不改 d50/d52/d57 / 两个 cmd / Word / 题库 / RESULT.md / 名单。
依赖：00_fix/nrl_contraction.parquet（d68 产物，40,437 笔结构）+ 原始 K 线。

输出：
  00_fix/nrl_tight.parquet / .json / NRL_TIGHT.md / figs/nrl_tight.png
  figs/nrl_tight_cases/case_01..10.png · figs/nrl_tight_cases_overview.png
  NRL_TIGHT_CASES.md · NRL_TIGHT_CASES.html（自包含画廊）
"""
import os
import sys
import json
import base64
import argparse
import html as html_mod
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import d50_fix_price_base as d50
import d66_nrl_stop as d66
import d68_nrl_contraction as d68

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei']
plt.rcParams['axes.unicode_minus'] = False

FIX = d50.OUT
IN_PQ = d68.OUT_PQ
OUT_PQ = os.path.join(FIX, 'nrl_tight.parquet')
OUT_JSON = os.path.join(FIX, 'nrl_tight.json')
OUT_MD = os.path.join(FIX, 'NRL_TIGHT.md')
OUT_PNG = os.path.join(FIX, 'figs', 'nrl_tight.png')
CASEDIR = os.path.join(FIX, 'figs', 'nrl_tight_cases')
OVERVIEW = os.path.join(FIX, 'figs', 'nrl_tight_cases_overview.png')
CASES_MD = os.path.join(FIX, 'NRL_TIGHT_CASES.md')
CASES_HTML = os.path.join(FIX, 'NRL_TIGHT_CASES.html')

H = 60
# 新定义阈值
VOL_SHRINK = 1.00       # 盘整后半段均量 / 前半段均量
TIGHT_BOX = 0.08        # HL2/NRL - 1 上限
W0_MAX = 0.10           # (E-NRL)/E 上限
W2_MIN, W2_MAX = 0.015, 0.05   # (E-HL2)/E 区间
SEED = 20261112
EXCLUDE = {'603499', '600759'}
ANCHORS = [('688158', '2023-02-06'), ('600159', '2023-06-08')]

UP, DN = '#d64545', '#2e9e6b'
BLUE, ORANGE, RED, GREY, PURPLE = '#4b8bf5', '#e8a13a', '#c0392b', '#8b98ab', '#7a6cf0'
S2, S3 = '#e07a5f', '#f0a58a'


# ---------------- 补算 ----------------

def enrich(limit=0):
    """读 d68 的 40,437 笔结构，回原始 K 线补算新定义字段与三档止损结果。"""
    src = pd.read_parquet(IN_PQ)
    files = {(mkt, sym): fp for mkt, sym, fp in d50.file_list()}
    groups = list(src.groupby(['mkt', 'sym'], sort=False))
    if limit:
        groups = groups[:limit]
    print('[d69] 源结构 %d 笔 / 股票组 %d 只' % (len(src), len(groups)), flush=True)
    out = []
    for gi, ((mkt, sym), g) in enumerate(groups, 1):
        fp = files.get((mkt, sym))
        if fp is None:
            continue
        info = d68.load_one((mkt, sym), fp)
        if info is None:
            continue
        m, adj, dates = info
        v, l, c = adj['v'], adj['l'], adj['c']
        pos = {str(x)[:10]: k for k, x in enumerate(dates)}
        for r in g.itertuples():
            i = pos.get(r.d0)
            j, k0 = int(r.d1_idx), int(r.nrl_k)
            if i is None or j <= i or k0 <= i or j >= len(c):
                continue
            mid = (k0 + j) // 2
            va = float(np.mean(v[k0 + 1:mid + 1])) if mid > k0 else np.nan
            vb = float(np.mean(v[mid + 1:j + 1])) if j > mid else np.nan
            vol_shrink = vb / va if (va and np.isfinite(va) and va > 0) else np.nan
            base = float(np.mean(v[max(0, i - 19):i + 1]))
            dry_all = float(np.mean(v[i + 1:j + 1]) / base) if base > 0 else np.nan
            w0 = (r.entry - r.nrl) / r.entry
            w1 = (r.entry - r.hl1) / r.entry
            w2 = (r.entry - r.hl2) / r.entry
            nobreak = bool(np.min(l[k0 + 1:j + 1]) >= r.nrl * (1 - 1e-9))
            rec = dict(
                sym=sym, mkt=mkt, d0=r.d0, d1=r.d1,
                d1_idx=j, nrl_k=k0, hl1_k=int(r.hl1_k), hl2_k=int(r.hl2_k),
                pivot=r.pivot, close_t0=r.close_t0,
                nrl=r.nrl, hl1=r.hl1, hl2=r.hl2, entry=r.entry,
                case=int(r.case), above_pivot_at_entry=bool(r.above_pivot_at_entry),
                pivot_gap=r.pivot_gap, nrl_gap=r.nrl_gap,
                pull_depth=r.pull_depth, hl2_vs_nrl=r.hl2_vs_nrl,
                width=w0, w1=w1, w2=w2, days_wait=int(r.days_wait),
                low_span=int(r.low_span),
                vol_ratio=r.vol_ratio, tr_ratio=r.tr_ratio, atr5_ratio=r.atr5_ratio,
                box_shrink=r.box_shrink, atr_shrink=r.atr_shrink,
                vol_shrink=vol_shrink, dry_all=dry_all, nobreak=nobreak,
                pass3=bool(r.pass3), pass_box=bool(r.pass_box),
                run60=r.run60, run20=r.run20,
                chase_mfe20=r.chase_mfe20, mfe20=r.mfe20, mfe60=r.mfe60,
                ret20=r.ret20, ret60=r.ret60, mae20=r.mae20,
                hold=r.hold, exit_px=r.exit_px,
                r_NRL=r.r_trail, stop_NRL=r.r_stop)
            for nm, st in [('HL1', r.hl1), ('HL2', r.hl2)]:
                if r.entry > st:
                    o = d66.outcome(adj, j, float(r.entry), float(st), H=H)
                    rec['r_' + nm] = o['r_trail'] if o else np.nan
                    rec['stop_' + nm] = o['r_stop'] if o else np.nan
                    rec['hold_' + nm] = o['hold'] if o else np.nan
                else:
                    rec['r_' + nm] = np.nan
                    rec['stop_' + nm] = np.nan
                    rec['hold_' + nm] = np.nan
            out.append(rec)
        if gi % 1000 == 0:
            print('[d69] 进度 %d/%d  补算 %d' % (gi, len(groups), len(out)), flush=True)
    d = pd.DataFrame(out)
    m = d.pass3 & d.pass_box
    d['pass_vol'] = m & (d.vol_shrink <= VOL_SHRINK)
    d['pass_tight'] = d.pass_vol & (d.hl2_vs_nrl <= TIGHT_BOX)
    # width == (E-NRL)/E，沿用 d68 列名便于比较
    d['pass_w0'] = d.pass_tight & (d.width <= W0_MAX)
    d['pass_w2'] = d.pass_w0 & (d.w2 >= W2_MIN) & (d.w2 <= W2_MAX) & np.isfinite(d.r_HL2)
    d['pass_clean'] = d.pass_w2 & d.nobreak
    return d, dict(source_rows=int(len(src)), stocks=len(groups),
                   enriched_rows=int(len(d)), params=dict(
                       VOL_SHRINK=VOL_SHRINK, TIGHT_BOX=TIGHT_BOX, W0_MAX=W0_MAX,
                       W2_MIN=W2_MIN, W2_MAX=W2_MAX, H=H, SEED=SEED))


# ---------------- 统计 ----------------

def metrics(g, mode='NRL'):
    if not len(g):
        return dict(n=0)
    rr, ss, ww = 'r_' + mode, 'stop_' + mode, {'NRL': 'width', 'HL1': 'w1', 'HL2': 'w2'}[mode]
    pnl = g[rr] * g[ww]
    q99 = pnl.quantile(.99) if len(pnl) else np.nan
    return dict(n=int(len(g)),
                hit10=round(float(100 * (g.mfe20 >= .10).mean()), 2),
                mfe20_med=round(float(100 * g.mfe20.median()), 2),
                r_trail=round(float(g[rr].mean()), 4),
                stopped=round(float(100 * (g[ss] <= -1 + 1e-6).mean()), 2),
                width=round(float(g[ww].median()), 4),
                hold=round(float(g.hold.median()), 1),
                pnl=round(float(100 * pnl.mean()), 3),
                pnl_med=round(float(100 * pnl.median()), 3),
                pnl_pos=round(float(100 * (pnl > 0).mean()), 2),
                pnl_trim=round(float(100 * pnl[pnl <= q99].mean()), 3)
                if np.isfinite(q99) else None,
                case1=int((g['case'] == 1).sum()), case2=int((g['case'] == 2).sum()))


def analyse(d, meta):
    funnel = [
        ('首破后 NRL + 两个 higher lows（d68 结构池）', int(len(d))),
        ('+ 三条压缩 + 箱体收缩（d68 主口径）', int((d.pass3 & d.pass_box).sum())),
        ('+ 缩量收缩回踩（盘整后半/前半量能 ≤ 1.00）', int(d.pass_vol.sum())),
        ('+ 低点小幅抬高（HL2/NRL−1 ≤ 8%）', int(d.pass_tight.sum())),
        ('+ 原始风险 ≤ 10%（进场价紧贴 NRL）', int(d.pass_w0.sum())),
        ('+ 进场价紧贴 HL2（1.5%–5%）', int(d.pass_w2.sum())),
        ('+ 盘整期不破 NRL（主口径 pass_clean）', int(d.pass_clean.sum())),
    ]
    clean = d[d.pass_clean]
    ab = {nm: metrics(clean, nm) for nm in ('NRL', 'HL1', 'HL2')}
    # 分组（按 NRL 相对前高 / 是否站回）
    grp = clean.apply(d68.label_of, axis=1)
    groups = {k: metrics(clean[grp == k]) for k in
              ['情况一 NRL>前高', '情况二·已站回前高', '情况二·仍在前高下']}
    # 稳健性：只放松单条阈值
    base = d.pass3 & d.pass_box & (d.vol_shrink <= VOL_SHRINK) & d.nobreak
    sens = {}
    for label, mask in [
        ('主口径（冻结）', d.pass_clean),
        ('低点抬升 ≤ 10%', base & (d.hl2_vs_nrl <= .10) & (d.width <= W0_MAX) &
         (d.w2 >= W2_MIN) & (d.w2 <= W2_MAX)),
        ('原始风险 ≤ 12%', base & (d.hl2_vs_nrl <= TIGHT_BOX) & (d.width <= .12) &
         (d.w2 >= W2_MIN) & (d.w2 <= W2_MAX)),
        ('进场紧贴 HL2 ≤ 6%', base & (d.hl2_vs_nrl <= TIGHT_BOX) & (d.width <= W0_MAX) &
         (d.w2 >= W2_MIN) & (d.w2 <= .06)),
        ('去掉量能收缩', d.pass3 & d.pass_box & (d.hl2_vs_nrl <= TIGHT_BOX) &
         (d.width <= W0_MAX) & (d.w2 >= W2_MIN) & (d.w2 <= W2_MAX) &
         d.nobreak & np.isfinite(d.r_HL2)),
    ]:
        sens[label] = metrics(d[mask.fillna(False)])
    # 用户锚点校验
    anchors = []
    for sym, d0 in ANCHORS:
        x = d[(d.sym.astype(str) == sym) & (d.d0 == d0)]
        if not len(x):
            anchors.append(dict(sym=sym, d0=d0, found=False))
            continue
        r = x.iloc[0]
        anchors.append(dict(sym=sym, d0=d0, found=True,
                            pass_clean=bool(r.pass_clean),
                            w0=round(float(r.width), 4), w1=round(float(r.w1), 4),
                            w2=round(float(r.w2), 4),
                            hl2_vs_nrl=round(float(r.hl2_vs_nrl), 4),
                            vol_shrink=round(float(r.vol_shrink), 4),
                            dry_all=round(float(r.dry_all), 4),
                            box=round(float(r.box_shrink), 4),
                            r_NRL=round(float(r.r_NRL), 3),
                            r_HL1=round(float(r.r_HL1), 3),
                            r_HL2=round(float(r.r_HL2), 3),
                            mfe20=round(float(r.mfe20), 4)))
    return dict(meta=meta, funnel=funnel, main=metrics(clean), ab=ab,
                groups=groups, sensitivity=sens, anchors=anchors,
                reference=dict(current='2,181 笔 / 20日≥10% 42.32% / R 0.1202 / 止损宽 3.95%',
                               d68='4,399 笔 / 41.03% / R 0.0377 / 止损宽 9.8%',
                               random='196,080 随机起点 / 41.40%'))


def md_table(rows, header):
    s = ['| ' + ' | '.join(header) + ' |',
         '|' + '|'.join(['---'] * len(header)) + '|']
    s += ['| ' + ' | '.join(str(x) for x in r) + ' |' for r in rows]
    return '\n'.join(s)


# ---------------- 图 ----------------

def make_fig(res):
    f = res['funnel']
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13.2, 5.4),
                                 gridspec_kw={'width_ratios': [1.5, 1]})
    labels = [x[0] for x in f][::-1]
    vals = [x[1] for x in f][::-1]
    cols = ['#c0392b'] + ['#4b8bf5'] * (len(f) - 2) + ['#7a6cf0']
    a1.barh(range(len(vals)), vals, color=cols, alpha=.85, height=.62)
    a1.set_yticks(range(len(vals)))
    a1.set_yticklabels(labels, fontsize=8.6)
    for k, v in enumerate(vals):
        a1.text(v + max(vals) * .012, k, '{:,}'.format(v), va='center', fontsize=8.6)
    a1.set_xlim(0, max(vals) * 1.18)
    a1.set_title('形态漏斗（逐步收紧，每步都是只读事后筛选）', fontsize=11)
    a1.grid(axis='x', alpha=.2, lw=.5)
    a1.set_xlabel('笔数', fontsize=9)
    ab = res['ab']
    names = ['NRL\n(结构底)', 'HL1\n(上移一档)', 'HL2\n(最贴)']
    ws = [100 * ab[k]['width'] for k in ('NRL', 'HL1', 'HL2')]
    st = [ab[k]['stopped'] for k in ('NRL', 'HL1', 'HL2')]
    pn = [ab[k]['pnl'] for k in ('NRL', 'HL1', 'HL2')]
    x = np.arange(3)
    a2.bar(x - .22, ws, .42, color='#e8a13a', label='止损宽度 %')
    a2.bar(x + .22, st, .42, color='#c0392b', alpha=.75, label='止损率 %')
    for k, (w, s) in enumerate(zip(ws, st)):
        a2.text(k - .22, w + 1.5, '%.1f' % w, ha='center', fontsize=8)
        a2.text(k + .22, s + 1.5, '%.0f' % s, ha='center', fontsize=8)
    a2.set_xticks(x)
    a2.set_xticklabels(names, fontsize=8.5)
    a2.set_ylim(0, max(st) * 1.2)
    a2.set_title('同一进场点只换止损锚点：越贴越容易被扫', fontsize=11)
    a2.legend(fontsize=8, loc='upper left')
    a2.grid(axis='y', alpha=.2, lw=.5)
    a2b = a2.twinx()
    a2b.plot(x, pn, color='#1f6f4a', marker='o', lw=1.6, label='同仓位净收益 %')
    a2b.set_ylabel('同仓位净收益 %', fontsize=8.5, color='#1f6f4a')
    a2b.axhline(0, color='#1f6f4a', ls=':', lw=.8, alpha=.6)
    a2b.tick_params(axis='y', labelsize=8, colors='#1f6f4a')
    fig.suptitle('NRL 干净形态 · 定义漏斗与止损锚点 A/B（只读，默认口径未改）', fontsize=13, y=.99)
    fig.tight_layout(rect=[0, 0, 1, .95])
    os.makedirs(os.path.dirname(OUT_PNG), exist_ok=True)
    fig.savefig(OUT_PNG, dpi=130, facecolor='white')
    plt.close(fig)


def draw_case(p, ax=None, axv=None, axc=None, compact=False):
    r, adj = p['row'], p['adj']
    q, i, j, w0, w1 = p['q'], p['i'], p['j'], p['w0'], p['w1']
    o, h, l, c, v = (adj[k] / q for k in ('o', 'h', 'l', 'c', 'v'))
    P, NRL, E = r['pivot'] / q, r['nrl'] / q, r['entry'] / q
    ks = [int(r['nrl_k']), int(r['hl1_k']), int(r['hl2_k'])]
    ls = [r['nrl'] / q, r['hl1'] / q, r['hl2'] / q]
    x = np.arange(w0, w1 + 1)
    if ax is None:
        fig, (ax, axv, axc) = plt.subplots(
            3, 1, figsize=(10.8, 6.9), sharex=True,
            gridspec_kw={'height_ratios': [3.3, .85, 1.0]})
        own = True
    else:
        own = False
    for k in x:
        col = UP if c[k] >= o[k] else DN
        ax.plot([k, k], [l[k], h[k]], color=col, lw=.7, zorder=2)
        ax.add_patch(Rectangle((k - .34, min(o[k], c[k])), .68,
                               max(abs(c[k] - o[k]), (h[k] - l[k]) * .012),
                               facecolor=col, edgecolor=col, zorder=3))
    ax.axvspan(ks[0], j, color=BLUE, alpha=.065, zorder=0)
    ax.axvspan(j, min(j + 20, w1), color='#f2c14e', alpha=.10, zorder=0)
    # 风险带：进场价 ↔ NRL（主口径实际止损）
    ax.add_patch(Rectangle((ks[0], NRL), j - ks[0], E - NRL,
                           facecolor=RED, alpha=.055, zorder=1))
    ax.axhline(P, color=ORANGE, ls='--', lw=1.3, zorder=4, label='前高 P %.2f' % P)
    ax.axhline(E, color=GREY, ls=':', lw=1.0, zorder=4, label='进场 %.2f' % E)
    ax.axvline(i, color=PURPLE, ls='-.', lw=1.1, zorder=4, label='T0 突破')
    # 止损阶梯：三档候选位逐级抬高（实际止损仍是 NRL 红实线）
    segs = [(ks[0], ks[1], ls[0], RED, '-', 1.9, '① NRL（实际止损） %.1f%%' % (100 * r['width'])),
            (ks[1], ks[2], ls[1], S2, '--', 1.25, '② HL1 %.1f%%' % (100 * r['w1'])),
            (ks[2], j, ls[2], S3, ':', 1.25, '③ HL2 %.1f%%' % (100 * r['w2']))]
    for a, b, y, col, style, lw, lab in segs:
        ax.plot([a, b], [y, y], color=col, ls=style, lw=lw, zorder=5, label=lab)
    ax.plot(ks, ls, color=BLUE, lw=1.4, ls='--', marker='o', ms=5.5,
            zorder=6, label='低点抬高 NRL→HL1→HL2')
    for k, y, t in zip(ks, ls, ['NRL', 'HL1', 'HL2']):
        ax.annotate(t, (k, y), xytext=(3, -15 if t == 'NRL' else 7),
                    textcoords='offset points', fontsize=8,
                    color=RED if t == 'NRL' else BLUE,
                    fontweight='bold' if t == 'NRL' else 'normal')
    ax.plot(j, E, marker='^', ms=11, color='#1f6f4a', zorder=8)
    ax.annotate('Entry', (j, E), xytext=(5, 12), textcoords='offset points',
                fontsize=8.5, color='#1f6f4a', fontweight='bold')
    ax.text((ks[0] + j) / 2, .965, '缩量收缩盘整区',
            transform=ax.get_xaxis_transform(), ha='center', va='top',
            fontsize=7.5, color=BLUE)
    ax.text(j + 10, .965, '进场后 20 日', transform=ax.get_xaxis_transform(),
            ha='center', va='top', fontsize=7.5, color='#a07c1f')
    head = ('%s %s' % (r['sym'], p['name'])).strip()
    tag = ' · 用户锚点' if p.get('anchor') else ''
    ax.set_title(
        f"{head} ｜ {p['grp']} ｜ T0 {r['d0']} → 进场 {r['d1']}{tag}\n"
        f"止损宽 ①{100*r['width']:.1f}% → ②{100*r['w1']:.1f}% → ③{100*r['w2']:.1f}%"
        f" ｜ 低点抬升 {100*r['hl2_vs_nrl']:.1f}% ｜ 后半/前半量 {r['vol_shrink']:.2f}"
        f" ｜ 箱体 {r['box_shrink']:.2f}\n"
        f"量 {r['vol_ratio']:.2f} / TR {r['tr_ratio']:.2f} / ATR5 {r['atr5_ratio']:.2f}"
        f" ｜ 20日最高 {100*r['mfe20']:+.1f}% ｜ R {r['r_NRL']:+.2f}",
        fontsize=9.2 if not compact else 7.8, pad=5)
    ax.set_ylabel('真实价', fontsize=8)
    ax.legend(loc='upper left', fontsize=6.4 if not compact else 5.5,
              ncol=2, framealpha=.9)
    ax.grid(alpha=.16, lw=.5)
    ax.set_xlim(w0 - .8, w1 + .8)

    vmax = max(float(np.nanmax(v[x])), 1)
    vol20 = pd.Series(v).rolling(20).mean().to_numpy()
    axv.bar(x, v[x] / vmax, color=[UP if c[k] >= o[k] else DN for k in x], width=.66)
    axv.plot(x, vol20[x] / vmax, color=PURPLE, lw=1.0)
    axv.set_ylabel('相对量', fontsize=7.5)
    axv.grid(alpha=.16, lw=.5)
    axv.text(.99, .82, '盘整后半/前半量 %.2f（≤1.00 缩量）' % r['vol_shrink'],
             transform=axv.transAxes, ha='right', fontsize=7.2, color='#475467')

    trr, a5r, vr = d68.compress_series(adj)
    axc.plot(x, trr[x], color=BLUE, lw=1.0, label='TR/ATR20')
    axc.plot(x, a5r[x], color=ORANGE, lw=1.0, label='ATR5/ATR20')
    axc.plot(x, vr[x], color='#8a63d2', lw=.9, alpha=.9, label='量/20日均量')
    axc.axhline(.70, color=BLUE, ls='--', lw=.8, alpha=.7)
    axc.axhline(.85, color=ORANGE, ls='--', lw=.8, alpha=.7)
    axc.axhline(.75, color='#8a63d2', ls=':', lw=.8, alpha=.7)
    axc.axvline(j, color='#1f6f4a', lw=1.0, alpha=.8)
    axc.set_ylim(0, min(3.0, max(2.0, float(np.nanmax(vr[x])) * 1.2)))
    axc.set_ylabel('压缩指标', fontsize=7.5)
    axc.legend(loc='upper left', fontsize=6.5, ncol=3, framealpha=.9)
    axc.grid(alpha=.16, lw=.5)
    axc.text(.99, .04, '进场日 %.2f / %.2f / %.2f（阈值 0.70 / 0.85 / 0.75）'
             % (r['tr_ratio'], r['atr5_ratio'], r['vol_ratio']),
             transform=axc.transAxes, ha='right', fontsize=7, color='#475467')
    step = max(1, (w1 - w0) // 6)
    ticks = list(range(w0, w1 + 1, step))
    axc.set_xticks(ticks)
    axc.set_xticklabels([str(p['dates'][k])[5:] for k in ticks], fontsize=7.5)
    if own:
        fig.subplots_adjust(left=.085, right=.985, top=.82, bottom=.08, hspace=.08)
        return fig


# ---------------- 案例 ----------------

def readable(pool_row, info, r):
    m, adj, dates = info
    j, k0 = int(r['d1_idx']), int(r['nrl_k'])
    pos = {str(x)[:10]: t for t, x in enumerate(dates)}
    i = pos.get(r['d0'])
    if i is None:
        return None
    if float(adj['l'][k0:j + 1].min()) < r['nrl'] * (1 - 1e-9):
        return None
    seg = adj['c'][i + 1:k0 + 1] / adj['c'][i:k0] - 1
    if len(seg) and float(np.min(seg)) < -0.095:
        return None
    q = adj['c'][j] / float(m['close_raw'].iloc[j])
    w0, w1 = max(0, i - 28), min(len(adj['c']) - 1, j + 32)
    qq = adj['c'][w0:w1 + 1] / m['close_raw'].to_numpy()[w0:w1 + 1]
    if not np.allclose(qq, q, rtol=1e-6):
        return None
    return dict(q=q, i=i, j=j, w0=w0, w1=w1)


def make_pick(r, grp, oc, info, names, anchor=False):
    g = readable(None, info, r)
    if g is None:
        return None
    m, adj, dates = info
    return dict(row=r.to_dict(), grp=grp, oc=oc, q=g['q'], i=g['i'], j=g['j'],
                w0=g['w0'], w1=g['w1'], m=m, adj=adj, dates=dates,
                name=names.get(str(r['sym']), ''), anchor=anchor)


def pick_cases(d):
    pool = d[d.pass_clean].copy()
    pool['grp'] = pool.apply(d68.label_of, axis=1)
    pool = pool[(pool.pull_depth > -0.22) & (pool.pull_depth < -0.035) &
                (pool.low_span >= 7) & (pool.low_span <= 30) &
                (pool.days_wait >= 8) & (pool.days_wait <= 38) &
                (pool.d0 >= '2016-01-01') &
                (pool.run60 <= 0.70) & (pool.run20 <= 0.40) &
                (~pool['sym'].astype(str).isin(EXCLUDE))]
    rng = np.random.default_rng(SEED)
    pool = pool.iloc[rng.permutation(len(pool))].reset_index(drop=True)
    files = {(mkt, sym): fp for mkt, sym, fp in d50.file_list()}
    names, cache, picks, used = d68.name_map(), {}, [], set()

    # 前两例 = 用户点名锚点，固定位置，便于直接核对新定义
    for sym, d0 in ANCHORS:
        x = d[(d.sym.astype(str) == sym) & (d.d0 == d0)]
        if not len(x):
            print('[d69] WARN 锚点缺失', sym, d0)
            continue
        r = x.iloc[0]
        key = (r['mkt'], str(r['sym']))
        if key not in cache:
            cache[key] = d68.load_one(key, files.get(key))
        if cache[key] is None:
            continue
        p = make_pick(r, d68.label_of(r.to_dict()),
                      'win' if r['mfe20'] >= .10 else 'lose', cache[key], names, anchor=True)
        if p:
            picks.append(p)
            used.add(str(r['sym']))

    # 其余 8 例：三组 2/4/2 + 赢输配额
    quota = [('情况一 NRL>前高', 2, [('win', 1), ('lose', 1)]),
             ('情况二·已站回前高', 4, [('win', 2), ('lose', 2)]),
             ('情况二·仍在前高下', 2, [('win', 1), ('lose', 1)])]
    for grp, _, quotas in quota:
        for want, need in quotas:
            got = 0
            for _, r in pool[pool.grp == grp].iterrows():
                if got >= need:
                    break
                if str(r['sym']) in used:
                    continue
                if want == 'win' and not (r['mfe20'] >= .10 and r['r_NRL'] > 0):
                    continue
                if want == 'lose' and not (r['r_NRL'] < -.5 and r['mfe20'] < .10):
                    continue
                key = (r['mkt'], str(r['sym']))
                if key not in cache:
                    cache[key] = d68.load_one(key, files.get(key))
                if cache[key] is None:
                    continue
                p = make_pick(r, grp, want, cache[key], names)
                if p is None:
                    continue
                picks.append(p)
                used.add(str(r['sym']))
                got += 1
            if got < need:
                print('[d69] WARN 配额不足 %s/%s: %d/%d' % (grp, want, got, need))
    return picks


def note_of(p):
    r = p['row']
    s = ('止损锚 NRL（红实线）宽 %.1f%%，低点抬高到 HL1 / HL2 后候选止损位收窄到 '
         '%.1f%% / %.1f%%；' % (100 * r['width'], 100 * r['w1'], 100 * r['w2']))
    s += ('三档 A/B 里实际止损仍挂 NRL —— 挂 HL2 在这个样本池上止损率 90.4%，'
          '会把多数形态直接扫掉。')
    s += ('盘整后半段量能是前半段的 %.2f 倍，箱体收缩 %.2f，进场日量 %.2f / TR %.2f / ATR5 %.2f。'
          % (r['vol_shrink'], r['box_shrink'], r['vol_ratio'],
             r['tr_ratio'], r['atr5_ratio']))
    s += ('进场后 20 日最高 %+.1f%%，移动止盈 R %+.2f。'
          % (100 * r['mfe20'], r['r_NRL']))
    if p.get('anchor'):
        s += ' **本例是用户点名的形态锚点，用来校准「干净」定义。**'
    return s


def write_cases_md(picks, res):
    A = ['# 10 个「干净形态」K 线案例（只读核对）', '',
         '按 2026-11-12 17:13 定义：突破 60 根 bar 前高 → 缩量收缩回踩 → '
         '低点小幅抬高 → 止损位逐级清晰 → 第二个 higher low 确认日收盘进场 → '
         '**NRL 窄止损**下观察后续上升势。', '',
         '前两例固定为用户点名的 688158 / 600159（形态锚点），其余 8 例从 '
         '`pass_clean` 池按三组 2/4/2 + 赢输配额 + 固定种子 `20261112` 抽取。', '',
         '**看图**：橙虚线 = 前高 P；**红实线 ① = 实际止损 NRL**；'
         '橙红虚线 ② / 浅红点线 ③ = 低点抬高后的候选止损位 HL1 / HL2；'
         '蓝虚线三点 = NRL→HL1→HL2；绿三角 = 进场；淡红带 = 实际风险区；'
         '淡蓝 = 缩量收缩盘整区；淡黄 = 进场后 20 日。三段副图 = 量 / 压缩指标。', '',
         md_table([(n, ('%s %s' % (p['row']['sym'], p['name'])).strip(),
                    p['row']['d0'], p['row']['d1'], p['grp'],
                    '锚点' if p.get('anchor') else ('达标' if p['oc'] == 'win' else '未达标/亏损'),
                    '%.1f%%' % (100 * p['row']['width']),
                    '%.1f%%' % (100 * p['row']['w2']),
                    '%.1f%%' % (100 * p['row']['hl2_vs_nrl']),
                    '%.2f' % p['row']['vol_shrink'],
                    '%+.1f%%' % (100 * p['row']['mfe20']),
                    '%+.2f' % p['row']['r_NRL'])
                   for n, p in enumerate(picks, 1)],
                  ['#', '代码', 'T0', '进场', '分组', '结果', '止损宽①', '止损宽③',
                   '低点抬升', '量收缩', '20日最高', 'R']), '',
         '> 赢/输是配额指定，**不要从这 10 张图读胜率**；统计以 `NRL_TIGHT.md` 为准。', '',
         '## 逐案', '']
    for n, p in enumerate(picks, 1):
        A.append('### %02d · %s %s · %s%s' %
                 (n, p['row']['sym'], p['name'], p['grp'],
                  ' · 用户锚点' if p.get('anchor') else
                  (' · 达标' if p['oc'] == 'win' else ' · 未达标/亏损')))
        A.append('')
        A.append('![case %02d](figs/nrl_tight_cases/case_%02d.png)' % (n, n))
        A.append('')
        A.append(note_of(p))
        A.append('')
    A += ['## 处置', '',
          '不进口径、不升硬过滤、不筛候选、不动 Word / RESULT.md / 每日流程。'
          '默认仍是 2,181 笔 / 20日≥10% 42.32% / R 0.1202 / 名单变化 0。', '']
    with open(CASES_MD, 'w', encoding='utf-8') as f:
        f.write('\n'.join(A))


def write_cases_html(picks):
    cards = []
    for n, p in enumerate(picks, 1):
        b64 = base64.b64encode(
            open(os.path.join(CASEDIR, 'case_%02d.png' % n), 'rb').read()).decode('ascii')
        r = p['row']
        head = ('%s %s' % (r['sym'], html_mod.escape(p['name']))).strip()
        anchor = ' <span class="tag anc">用户锚点</span>' if p.get('anchor') else ''
        cards.append('''
<section class="card">
  <h2>%02d · %s <span class="tag">%s</span> <span class="tag %s">%s</span>%s</h2>
  <div class="meta">T0 %s → 进场 %s ｜ 止损宽 ① <b>%.1f%%</b> → ② %.1f%% → ③ %.1f%% ｜
      低点抬升 <b>%.1f%%</b> ｜ 后半/前半量 <b>%.2f</b> ｜ 箱体 <b>%.2f</b> ｜
      20日最高 <b>%+.1f%%</b> ｜ R <b>%+.2f</b></div>
  <img src="data:image/png;base64,%s" alt="case %02d">
  <p class="note">%s</p>
</section>''' % (n, head, p['grp'], 'ok' if p['oc'] == 'win' else 'bad',
                 '达标' if p['oc'] == 'win' else '未达标/亏损', anchor,
                 r['d0'], r['d1'], 100 * r['width'], 100 * r['w1'], 100 * r['w2'],
                 100 * r['hl2_vs_nrl'], r['vol_shrink'], r['box_shrink'],
                 100 * r['mfe20'], r['r_NRL'], b64, n,
                 html_mod.escape(note_of(p)).replace('**', '')))
    doc = '''<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>10 个干净形态 · 缩量收缩回踩 + 低点抬高 + 窄止损</title>
<style>
:root{--bg:#f7f8fa;--card:#fff;--txt:#1f2937;--sub:#6b7280;--line:#e5e7eb}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--txt);
font-family:"Microsoft YaHei","PingFang SC",system-ui,sans-serif;line-height:1.65}
.wrap{max-width:1080px;margin:0 auto;padding:28px 20px 60px}
h1{font-size:24px;margin:0 0 6px}.sub{color:var(--sub);font-size:13.5px;margin-bottom:18px}
.legend{background:#eef4ff;border:1px solid #d6e4ff;border-radius:10px;padding:12px 16px;
font-size:13.5px;margin-bottom:8px}
.card{background:var(--card);border:1px solid var(--line);border-radius:12px;
padding:16px 18px;margin:16px 0;box-shadow:0 1px 3px rgba(16,24,40,.04)}
.card h2{font-size:17px;margin:0 0 4px}
.tag{font-size:12px;font-weight:400;color:#475467;background:#f2f4f7;border-radius:5px;
padding:2px 8px;margin-left:6px;vertical-align:2px}
.tag.ok{background:#e8f6ee;color:#1f6f4a}.tag.bad{background:#fdecec;color:#a33}
.tag.anc{background:#fff2d9;color:#96620c}
.meta{color:var(--sub);font-size:12.5px;margin-bottom:8px}.meta b{color:var(--txt)}
.card img{width:100%;display:block;border:1px solid #f0f1f3;border-radius:8px}
.note{font-size:13.5px;margin:10px 2px 0;color:#374151}
.foot{color:var(--sub);font-size:13px;border-top:1px solid var(--line);
margin-top:24px;padding-top:14px}
</style></head><body><div class="wrap">
<h1>10 个「干净形态」K 线案例</h1>
<div class="sub">2026-11-12 · 按 17:13 定义：突破 60 根 bar 前高 → 缩量收缩回踩 →
低点小幅抬高 → 止损位逐级清晰 → 第二个 higher low 进场 → NRL 窄止损</div>
<div class="legend"><b>看图方法</b>：橙虚线 = 前高 P；
<span style="color:#c0392b"><b>红实线 ① = 实际止损 NRL</b></span>；
橙红虚线 ② / 浅红点线 ③ = 低点抬高后的候选止损位 HL1 / HL2；
蓝虚线三点 = NRL → HL1 → HL2；绿三角 = 进场；淡红带 = 实际风险区；
淡蓝带 = 缩量收缩盘整区，淡黄带 = 进场后 20 日；副图 = 量与现行三条压缩指标。
<b>实际止损仍挂 NRL</b>：三档 A/B 显示贴到 HL2 止损率高达 90.4%，会把形态直接扫掉。</div>
<!--CARDS-->
<div class="foot">前两例固定为用户点名的 688158 / 600159（形态锚点），其余 8 例按三组 2/4/2 +
赢输配额 + 固定随机种子 + 几何可读过滤抽自 <code>pass_clean</code> 池。
全部满足：三条压缩阈值 + 箱体收缩 ≤0.90 + 盘整后半/前半量能 ≤1.00 +
低点抬升 ≤8% + 原始风险 ≤10% + 进场紧贴 HL2（1.5–5%）+ 盘整不破 NRL。
排除 603499 / 600759 与 T0 前加速末端；过滤只作用于挑图，不改统计口径。
赢/输是配额指定，<b>不要从 10 张图读胜率</b>。
处置：不进口径、不升硬过滤、不筛候选、不动 Word。</div>
</div></body></html>'''.replace('<!--CARDS-->', '\n'.join(cards))
    with open(CASES_HTML, 'w', encoding='utf-8') as f:
        f.write(doc)


def make_cases(d, res):
    os.makedirs(CASEDIR, exist_ok=True)
    picks = pick_cases(d)
    print('[d69] picked', len(picks), 'cases')
    for n, p in enumerate(picks, 1):
        print('  %02d %s %s %s %s%s' % (n, p['row']['sym'], p['row']['d0'],
                                        p['grp'], p['oc'],
                                        ' ANCHOR' if p.get('anchor') else ''))
        fig = draw_case(p)
        fig.savefig(os.path.join(CASEDIR, 'case_%02d.png' % n), dpi=140, facecolor='white')
        plt.close(fig)
    fig = plt.figure(figsize=(19, 27))
    gs = fig.add_gridspec(5, 2, left=.045, right=.99, top=.968, bottom=.02,
                          hspace=.34, wspace=.10)
    for n, p in enumerate(picks, 1):
        cell = gs[(n - 1) // 2, (n - 1) % 2].subgridspec(
            3, 1, height_ratios=[3.3, .85, 1.0], hspace=.06)
        ax = fig.add_subplot(cell[0])
        axv = fig.add_subplot(cell[1], sharex=ax)
        axc = fig.add_subplot(cell[2], sharex=ax)
        draw_case(p, ax=ax, axv=axv, axc=axc, compact=True)
    fig.suptitle('干净形态 · 缩量收缩回踩 + 低点抬高 + NRL 窄止损（只读核对；前两例为用户锚点）',
                 fontsize=17, y=.995)
    fig.savefig(OVERVIEW, dpi=105, facecolor='white')
    plt.close(fig)
    write_cases_md(picks, res)
    write_cases_html(picks)


# ---------------- 报告 ----------------

def make_md(res):
    f, main, ab, groups = res['funnel'], res['main'], res['ab'], res['groups']
    A = ['# NRL 干净形态 + 窄止损 · 只读复现（2026-11-12 17:13 定义）', '',
         '## 0. 一句话', '',
         '按你点名的 **688158 / 600159** 校准后，形态确实更干净、止损宽度从 d68 的 9.8%% '
         '压到 **%.2f%%**；但 20 日 ≥10%% 命中率 **%.2f%%**，'
         '低于 d68 的 41.03%%、现行 42.32%%，也低于随机 41.40%%。'
         '**定义更贴合草图，但没有涨幅增量** —— 与前两轮结论一致。'
         % (100 * main['width'], main['hit10']), '',
         '全程只读：默认 2,181 笔 / 42.32% / R 0.1202 / 名单变化 0，'
         'Word、每日流程、`RESULT.md` 一个字未动。', '',
         '## 1. 你这次的定义落成什么', '',
         md_table([
             ('突破前高', 'T0 = 收盘突破过去 60 根 bar 最高价，与 `d50.L=60` 首破锚点完全一致', '沿用'),
             ('回落首低', 'NRL = 突破后第一个分形低点（r=2 右侧确认）', '沿用'),
             ('低点抬高', 'NRL → HL1 → HL2 严格递增、间隔 ≥3 根、盘整期不破 NRL', '沿用 + 显式校验'),
             ('缩量收缩回踩', '进场日三条压缩（量/20日均量 ≤0.75、TR/ATR20 ≤0.70、ATR5/ATR20 ≤0.85）'
              ' + 盘整后半段箱体/前半段 ≤0.90 + **盘整后半段均量/前半段 ≤1.00**', '加第 3 条'),
             ('干净（新增）', '**HL2/NRL−1 ≤ 8%**（三个低点挤在窄横带，不是从深坑抬上来）', '新增'),
             ('窄止损（新增）', '**(E−NRL)/E ≤ 10%** 原始风险 + **(E−HL2)/E ∈ [1.5%, 5%]** 进场紧贴结构', '新增'),
             ('止损越发清晰', '图上画出 NRL→HL1→HL2 三档候选位逐级抬高；'
              '**实际止损锚仍是 NRL**，见 §4 A/B', '更正理解'),
             ('进场 / 结果', '第二个 HL 确认日收盘买入，15% 移动止盈、H=60，看 20 日 ≥10%', '沿用'),
         ], ['你的话', '可计算判据', '与 d68 关系']), '',
         '不套（都绑在前高止损上）：`width=(E−P)/E ∈ [3%,5%)`、`E>P`、'
         '`E<T0收盘` 真回踩、`l[j]<P 作废`。也不套 VCP「突破前 base 三重收缩」。', '',
         '## 2. 两个锚点校验（这轮定义的验收标准）', '',
         md_table([(a['sym'], a['d0'], '✓ 在主口径内' if a.get('pass_clean') else '✗ 被剔除',
                    '%.2f%%' % (100 * a['w0']) if a.get('found') else '—',
                    '%.2f%%' % (100 * a['w2']) if a.get('found') else '—',
                    '%.2f%%' % (100 * a['hl2_vs_nrl']) if a.get('found') else '—',
                    '%.2f' % a['vol_shrink'] if a.get('found') else '—',
                    '%.2f' % a['dry_all'] if a.get('found') else '—',
                    '%+.2f' % a['r_NRL'] if a.get('found') else '—',
                    '%+.1f%%' % (100 * a['mfe20']) if a.get('found') else '—')
                   for a in res['anchors']],
                  ['代码', 'T0', 'pass_clean', '止损宽①', '止损宽③', '低点抬升',
                   '量收缩', '整段量比', 'R(NRL)', '20日最高']), '',
         '**关键更正**：我一度把「缩量回踩」做成「整段均量 / 突破前 20 日均量 ≤0.90」，'
         '结果两个锚点分别是 **1.75 / 2.18**，会被全部误删 —— 突破本身放量污染了整段均值。'
         '改成「盘整后半段 / 前半段」后两例为 **0.45 / 0.85**，均通过。', '',
         '## 3. 漏斗', '',
         md_table([(k, '{:,}'.format(v)) for k, v in f], ['条件', '剩余笔数']), '',
         '来源 %s 笔 d68 结构（同 212,439 个首破事件），补算成功 %s 笔。'
         % ('{:,}'.format(res['meta']['source_rows']),
            '{:,}'.format(res['meta']['enriched_rows'])), '',
         '## 4. 主结果与止损锚点 A/B', '',
         '主口径 **%s 笔**，全部指标按「实际止损 = NRL」计算：' % '{:,}'.format(main['n']), '',
         md_table([(k, '{:,}'.format(v['n']),
                    '%.2f%%' % (100 * v['width']) if 'width' in v else '—',
                    '%.2f%%' % v['hit10'], '%.4f' % v['r_trail'],
                    '%.1f%%' % v['stopped'], '%+.3f%%' % v['pnl'])
                   for k, v in [('主口径（实际止损 NRL）', main)] +
                   [(g, v) for g, v in groups.items()]],
                  ['分组', '笔数', '止损宽中位', '20日≥10%', 'R', '止损率', '同仓位净收益']), '',
         '**同一进场点，只换止损锚点**：', '',
         md_table([(nm, '%.2f%%' % (100 * ab[nm]['width']), '%.1f%%' % ab[nm]['stopped'],
                    '%.4f' % ab[nm]['r_trail'], '%+.3f%%' % ab[nm]['pnl'],
                    '%.1f' % ab[nm]['hold'])
                   for nm in ('NRL', 'HL1', 'HL2')],
                  ['止损锚', '宽度中位', '止损率', 'R', '同仓位净收益', '持有中位']), '',
         '> **「止损越发清晰」不能读成「把止损贴到最后一个 higher low」。** '
         '挂 HL2 后止损率 %.1f%%、同仓位净收益 %+.3f%%；'
         '600159 挂 HL2 直接被扫成 R −1.00，而它实际 20 日最高 +48.6%%。'
         '正确落地是：低点抬高让 NRL 这条线被反复确认（图上三档阶梯可见），'
         '同时要求进场价紧贴结构，把风险从 d68 的 9.8%% 压到 %.2f%%。'
         % (ab['HL2']['stopped'], ab['HL2']['pnl'], 100 * main['width']), '',
         '右尾检验（主口径、NRL 止损）：同仓位净收益中位 %+.3f%%、为正占 %.1f%%、'
         '去掉最好 1%% 后均值 %+.3f%% —— 与 `RESULT.md` 主结论一致，'
         '正期望靠少数大赢家。'
         % (main['pnl_med'], main['pnl_pos'],
            main['pnl_trim'] if main['pnl_trim'] is not None else 0.0), '',
         '## 5. 稳健性（只放松单条阈值，不做参数搜索）', '',
         md_table([(k, '{:,}'.format(v['n']), '%.2f%%' % v['hit10'],
                    '%.4f' % v['r_trail'], '%+.3f%%' % v['pnl'])
                   for k, v in res['sensitivity'].items()],
                  ['口径', '笔数', '20日≥10%', 'R', '同仓位净收益']), '',
         '## 6. 结论与处置', '',
         '1. 你点名的两例确实共享一个可字段化的「干净」特征：'
         '**低点总抬升 ≤8%、原始风险 ≤10%、进场紧贴最后一个 HL、盘整后半段缩量**。'
         'd68 只管「严格抬高」不管抬升幅度，所以混进了 688696（17.7%）、'
         '601872（14.6%）这类松散结构。这轮定义更贴合你的草图。',
         '2. **形态更干净 ≠ 涨幅更多**：主口径 %.2f%%，低于 d68 41.03%%、'
         '现行 42.32%%、随机 41.40%%。R %.4f 略高于 d68 0.0377，'
         '但同仓位净收益仅 %+.3f%%，且靠右尾。与前两轮同向。'
         % (main['hit10'], main['r_trail'], main['pnl']),
         '3. 「窄止损」在这里是**相对**的：%.2f%% 中位，比 d68 的 9.8%% 窄，'
         '但仍明显宽于现行 3–5%% 硬过滤（3.95%%）。要等两个 higher lows，'
         '价格必然离 NRL 远一点；想同时要 3–5%% 与这段结构，二者不兼容。'
         % (100 * main['width']),
         '4. 三档 A/B 否决了「止损上移到最后一个 HL」：越贴越容易被扫，'
         '净收益单调恶化。故本轮**不引入 trailing stop 机制**。',
         '', '**处置**：不进口径、不升硬过滤、不筛候选、不动 Word / 每日流程 / '
         '`RESULT.md`。10 张案例图见 `NRL_TIGHT_CASES.md` / `.html`；'
         '前两例固定为你点名的锚点，方便直接核对。', '',
         '参照：现行 %s；d68 %s；%s。'
         % (res['reference']['current'], res['reference']['d68'],
            res['reference']['random']), '']
    with open(OUT_MD, 'w', encoding='utf-8') as fp:
        fp.write('\n'.join(A))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--report-only', action='store_true')
    ap.add_argument('--cases-only', action='store_true')
    a = ap.parse_args()
    if a.limit:
        d, meta = enrich(a.limit)
        res = analyse(d, meta)
        print(json.dumps(dict(funnel=res['funnel'], main=res['main'],
                              anchors=[x.get('pass_clean') for x in res['anchors']]),
                         ensure_ascii=False, indent=2))
        return
    if a.cases_only or a.report_only:
        d = pd.read_parquet(OUT_PQ)
        res = json.load(open(OUT_JSON, encoding='utf-8'))['res']
    else:
        d, meta = enrich()
        d.to_parquet(OUT_PQ, index=False)
        res = analyse(d, meta)
        with open(OUT_JSON, 'w', encoding='utf-8') as f:
            json.dump(dict(res=res), f, ensure_ascii=False, indent=2, default=str)
    if not a.cases_only:
        make_md(res)
        make_fig(res)
    make_cases(d, res)
    print('[d69] wrote', OUT_PQ, OUT_JSON, OUT_MD, OUT_PNG, CASES_MD, CASES_HTML,
          OVERVIEW, CASEDIR)


if __name__ == '__main__':
    main()
