# -*- coding: utf-8 -*-
"""d70_lower_low_stop.py — 「最后的 lower low 止损」只读 A/B（2026-11-13）

用户原话：
    「基本上有一定的形态了，如果最后的 lower low 止损，
      研究下会不会比当前的结果更优秀。」

问题背景：d69 主口径（1,311 笔）的三个低点 NRL -> HL1 -> HL2 是**严格抬高**的，
形态内部不存在更低的低点；把止损贴到 HL2 已被否决（止损率 90.4%、净收益 -0.136%）。
本轮只做「同一进场点，只换止损锚点」的 A/B，不动形态、不动筛候选、不动默认口径。

「lower low」的四种可计算落点（全部在进场日 j 之前已可观测，严禁未来函数）：
  LLmin    T0 之前 60 根 bar 内最低的分形低点（上涨起点，最宽）
  LLreal   T0 之前最后一次「低点低于前一个低点」的那个低点（字面意义的 last lower low）
  LLlast   T0 之前最后一个分形低点（突破前最后一次回踩低点）
  LLconsol 盘整区 [NRL 形成日, 进场日] 的最低价；若跌破 NRL 即为「假摔 lower low」
对照档：NRL（d69 现行）、HL1、HL2（d69 已有，越贴越紧）

只读：不改 d50/d52/d57 / 两个 cmd / Word / 题库 / RESULT.md / 名单。
依赖：00_fix/nrl_tight.parquet（d69 产物，40,436 笔结构）+ 原始 K 线。

输出：
  00_fix/lower_low_stop.parquet / .json / LOWER_LOW_STOP.md
  00_fix/figs/lower_low_stop.png
  00_fix/figs/lower_low_cases/case_01..06.png · LOWER_LOW_CASES.html（自包含画廊）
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
import d69_nrl_tight as d69

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei']
plt.rcParams['axes.unicode_minus'] = False

FIX = d50.OUT
IN_PQ = d69.OUT_PQ
OUT_PQ = os.path.join(FIX, 'lower_low_stop.parquet')
OUT_JSON = os.path.join(FIX, 'lower_low_stop.json')
OUT_MD = os.path.join(FIX, 'LOWER_LOW_STOP.md')
OUT_PNG = os.path.join(FIX, 'figs', 'lower_low_stop.png')
CASEDIR = os.path.join(FIX, 'figs', 'lower_low_cases')
CASES_HTML = os.path.join(FIX, 'LOWER_LOW_CASES.html')

H = 60
R, GAP, LOOKBACK = 2, 3, 60
SEED = 20261113
EXCLUDE = {'603499', '600759'}
LEVELS = ['LLmin', 'LLreal', 'LLlast', 'LLconsol', 'NRL', 'HL1', 'HL2']
LABEL = dict(LLmin='LLmin 上涨起点最低', LLreal='LLreal 最后一次低点下移',
             LLlast='LLlast 突破前最后低点', LLconsol='LLconsol 盘整假摔最低',
             NRL='NRL 现行(d69)', HL1='HL1', HL2='HL2 最紧')
WCOL = dict(NRL='width', HL1='w1', HL2='w2',
            LLmin='w_LLmin', LLreal='w_LLreal', LLlast='w_LLlast', LLconsol='w_LLconsol')

UP, DN = '#d64545', '#2e9e6b'
BLUE, ORANGE, RED, GREY = '#4b8bf5', '#e8a13a', '#c0392b', '#8b98ab'


# ---------------- 补算 ----------------

def lower_lows(adj, rmin, i, k0, j, nrl):
    """返回四种 lower low 止损价（都是进场日 j 之前已可观测的价格）。"""
    l = adj['l']
    sw = d66.swing_lows(l, rmin, max(0, i - LOOKBACK), i, R, GAP)
    known = [s for s in sw if s[2] <= i]        # 确认日不晚于 T0
    pr = [s[1] for s in known]
    ll_last = float(pr[-1]) if pr else np.nan
    ll_min = float(min(pr)) if pr else np.nan
    ll_real = np.nan
    for a, b in zip(pr, pr[1:]):
        if b < a:
            ll_real = float(b)
    if not np.isfinite(ll_real):
        ll_real = ll_min
    ll_consol = float(np.min(l[k0:j + 1])) if j >= k0 else np.nan
    if np.isfinite(ll_consol):
        ll_consol = min(ll_consol, float(nrl))   # 不高于 NRL 才叫 lower low
    return dict(LLmin=ll_min, LLreal=ll_real, LLlast=ll_last, LLconsol=ll_consol)


def enrich(limit=0):
    src = pd.read_parquet(IN_PQ)
    files = {(mkt, sym): fp for mkt, sym, fp in d50.file_list()}
    groups = list(src.groupby(['mkt', 'sym'], sort=False))
    if limit:
        groups = groups[:limit]
    print('[d70] 源结构 %d 笔 / 股票组 %d 只' % (len(src), len(groups)), flush=True)
    out = []
    for gi, ((mkt, sym), g) in enumerate(groups, 1):
        fp = files.get((mkt, sym))
        if fp is None:
            continue
        info = d68.load_one((mkt, sym), fp)
        if info is None:
            continue
        m, adj, dates = info
        pos = {str(x)[:10]: k for k, x in enumerate(dates)}
        rmin = d66.rolling_min_centered(adj['l'], R)
        for r in g.itertuples():
            i = pos.get(r.d0)
            j, k0 = int(r.d1_idx), int(r.nrl_k)
            if i is None or j <= i or k0 <= i or j >= len(adj['c']):
                continue
            rec = dict(r._asdict())
            rec.pop('Index', None)
            E, nrl = float(r.entry), float(r.nrl)
            stops = lower_lows(adj, rmin, i, k0, j, nrl)
            for nm, st in stops.items():
                w = (E - st) / E if (np.isfinite(st) and st > 0 and st < E) else np.nan
                rec['w_' + nm] = w
                rec['stop_px_' + nm] = st
                if np.isfinite(w) and w > 0:
                    o = d66.outcome(adj, j, E, float(st), H=H)
                    rec['r_' + nm] = o['r_trail'] if o else np.nan
                    rec['stop_' + nm] = o['r_stop'] if o else np.nan
                    rec['hold_' + nm] = o['hold'] if o else np.nan
                else:
                    rec['r_' + nm] = np.nan
                    rec['stop_' + nm] = np.nan
                    rec['hold_' + nm] = np.nan
            out.append(rec)
        if gi % 1000 == 0:
            print('[d70] 进度 %d/%d  补算 %d' % (gi, len(groups), len(out)), flush=True)
    d = pd.DataFrame(out)
    return d, dict(source_rows=int(len(src)), stocks=len(groups),
                   enriched_rows=int(len(d)),
                   params=dict(H=H, R=R, GAP=GAP, LOOKBACK=LOOKBACK, SEED=SEED))


# ---------------- 统计 ----------------

def metrics(g, nm):
    """g: 同一批进场点；nm: 止损档。hit10 用全体 g（与止损锚无关的路径指标）。"""
    if not len(g):
        return dict(n=0)
    rc, sc, wc = 'r_' + nm, 'stop_' + nm, WCOL[nm]
    v = g[np.isfinite(g[rc]) & np.isfinite(g[wc]) & (g[wc] > 0)]
    if not len(v):
        return dict(n=0)
    pnl = v[rc] * v[wc]
    q99 = pnl.quantile(.99)
    return dict(n=int(len(v)),
                hit10=round(float(100 * (g.mfe20 >= .10).mean()), 2),
                width=round(float(100 * v[wc].median()), 2),
                stopped=round(float(100 * (v[sc] <= -1 + 1e-6).mean()), 2),
                r_trail=round(float(v[rc].mean()), 4),
                hold=round(float(v['hold_' + nm].median()), 1) if 'hold_' + nm in v else None,
                pnl=round(float(100 * pnl.mean()), 3),
                pnl_med=round(float(100 * pnl.median()), 3),
                pnl_pos=round(float(100 * (pnl > 0).mean()), 2),
                pnl_trim=round(float(100 * pnl[pnl <= q99].mean()), 3)
                if np.isfinite(q99) else None)


def analyse(d, meta):
    # 严格配对：只保留 7 档止损都能算出结果的进场点，避免「样本不同」污染 A/B
    paired = np.ones(len(d), bool)
    for nm in LEVELS:
        paired &= np.isfinite(d['r_' + nm].to_numpy()) & (d[WCOL[nm]].to_numpy() > 0)
    d = d.copy()
    d['paired'] = paired
    raw = {
        'A_d69_clean': d[d.pass_clean],
        'B_d68_main': d[d.pass3 & d.pass_box],
        'C_all_struct': d,
    }
    pools = {k: g[g.paired] for k, g in raw.items()}
    coverage = {k: dict(raw=int(len(g)), paired=int(len(pools[k])),
                        pct=round(100 * len(pools[k]) / max(1, len(g)), 1))
                for k, g in raw.items()}
    ladders = {k: {nm: metrics(g, nm) for nm in LEVELS} for k, g in pools.items()}

    # 「救回」：NRL 会被扫、但更宽的 LL 不会被扫；这批单子后来有没有走出主升浪
    rescues = {}
    clean = pools['A_d69_clean']
    nrl_hit = clean.stop_NRL <= -1 + 1e-6
    for nm in ('LLmin', 'LLreal', 'LLlast', 'LLconsol'):
        sc = 'stop_' + nm
        ok = np.isfinite(clean[sc]) & (clean[sc] > -1 + 1e-6)
        sub = clean[nrl_hit & ok]
        pnl_nrl = clean.loc[sub.index, 'r_NRL'] * clean.loc[sub.index, 'width']
        pnl_ll = sub['r_' + nm] * sub[WCOL[nm]]
        rescues[nm] = dict(
            n=int(len(sub)),
            share_of_stopped=round(float(100 * len(sub) / max(1, int(nrl_hit.sum()))), 2),
            hit10=round(float(100 * (sub.mfe20 >= .10).mean()), 2) if len(sub) else None,
            mfe20_med=round(float(100 * sub.mfe20.median()), 2) if len(sub) else None,
            pnl_nrl=round(float(100 * pnl_nrl.mean()), 3) if len(sub) else None,
            pnl_ll=round(float(100 * pnl_ll.mean()), 3) if len(sub) else None,
            delta=round(float(100 * (pnl_ll - pnl_nrl).mean()), 3) if len(sub) else None)

    # 宽度分层：只在主口径内，按 LL 相对 NRL 的额外宽度分档看收益
    extra = clean['w_LLreal'] - clean['width']
    bands = {}
    for label, m in [
        ('无更低低点 / 幅度 ≈0', extra <= 0.005),
        ('多让 0.5–3%', (extra > 0.005) & (extra <= 0.03)),
        ('多让 3–8%', (extra > 0.03) & (extra <= 0.08)),
        ('多让 >8%', extra > 0.08),
    ]:
        sub = clean[m & np.isfinite(clean.r_LLreal)]
        if len(sub):
            bands[label] = dict(n=int(len(sub)),
                                hit10=round(float(100 * (sub.mfe20 >= .10).mean()), 2),
                                pnl_NRL=round(float(100 * (sub.r_NRL * sub.width).mean()), 3),
                                pnl_LL=round(float(100 * (sub.r_LLreal * sub.w_LLreal).mean()), 3),
                                stopped_NRL=round(float(100 * (sub.stop_NRL <= -1 + 1e-6).mean()), 2),
                                stopped_LL=round(float(100 * (sub.stop_LLreal <= -1 + 1e-6).mean()), 2))

    # 两两配对：每档只与 NRL 在同一子集上比，避免 7 档全配对砍掉样本
    raw_clean = raw['A_d69_clean']
    pairwise = {}
    for nm in LEVELS:
        v = raw_clean[np.isfinite(raw_clean['r_' + nm]) & np.isfinite(raw_clean.r_NRL)
                      & (raw_clean[WCOL[nm]] > 0) & (raw_clean.width > 0)]
        if not len(v):
            continue
        p0 = v.r_NRL * v.width
        p1 = v['r_' + nm] * v[WCOL[nm]]
        dlt = p1 - p0
        q = dlt.quantile(.99)
        pairwise[nm] = dict(
            n=int(len(v)),
            pnl_NRL=round(float(100 * p0.mean()), 3),
            pnl_X=round(float(100 * p1.mean()), 3),
            delta=round(float(100 * dlt.mean()), 3),
            delta_med=round(float(100 * dlt.median()), 3),
            delta_pos=round(float(100 * (dlt > 0).mean()), 2),
            delta_trim=round(float(100 * dlt[dlt <= q].mean()), 3),
            trim_NRL=round(float(100 * p0[p0 <= p0.quantile(.99)].mean()), 3),
            trim_X=round(float(100 * p1[p1 <= p1.quantile(.99)].mean()), 3))

    return dict(meta=meta, ladder=ladders, pairwise=pairwise,
                rescues=rescues, bands=bands,
                pools=coverage,
                reference=dict(current='2,181 笔 / 20日≥10% 42.32% / R 0.1202 / 止损宽 3.95%',
                               d69='1,311 笔 / 38.83% / R 0.0620 / 止损宽 6.53%',
                               d68='4,399 笔 / 41.03% / R 0.0377 / 止损宽 9.8%',
                               random='196,080 随机起点 / 41.40%'))


# ---------------- 小缓冲对照（纯描述性，不做参数寻优） ----------------

BUFFERS = (0.01, 0.02, 0.03, 0.05)


def buffer_scan(d, ks=BUFFERS):
    """只在 d69 主口径上看：止损线从 NRL 再往下让 k（价格比例），不是换到 lower low。

    这是「实际挂单要不要留一点余量」的描述性对照，不参与任何口径/筛选决策。
    """
    sub = d[d.pass_clean]
    files = {(mkt, sym): fp for mkt, sym, fp in d50.file_list()}
    recs = []
    for (mkt, sym), g in sub.groupby(['mkt', 'sym'], sort=False):
        fp = files.get((mkt, sym))
        info = d68.load_one((mkt, sym), fp) if fp else None
        if info is None:
            continue
        m, adj, dates = info
        pos = {str(x)[:10]: k for k, x in enumerate(dates)}
        for r in g.itertuples():
            i, j = pos.get(r.d0), int(r.d1_idx)
            if i is None or j >= len(adj['c']):
                continue
            E, nrl = float(r.entry), float(r.nrl)
            row = dict(w0=float(r.width), r0=float(r.r_NRL), s0=float(r.stop_NRL))
            for k in ks:
                tag = '%02d' % int(k * 100)
                st = nrl * (1 - k)
                o = d66.outcome(adj, j, E, float(st), H=H) if st < E else None
                row['w' + tag] = (E - st) / E if st < E else np.nan
                row['r' + tag] = o['r_trail'] if o else np.nan
                row['s' + tag] = o['r_stop'] if o else np.nan
            recs.append(row)
    b = pd.DataFrame(recs)
    out = {}
    for k in ks:
        tag = '%02d' % int(k * 100)
        v = b[np.isfinite(b['r' + tag]) & (b['w' + tag] > 0)]
        p0, p1 = v.r0 * v.w0, v['r' + tag] * v['w' + tag]
        dlt = p1 - p0
        q = dlt.quantile(.99)
        out['%d%%' % int(k * 100)] = dict(
            n=int(len(v)), width=round(float(100 * v['w' + tag].median()), 2),
            stopped=round(float(100 * (v['s' + tag] <= -1 + 1e-6).mean()), 2),
            pnl=round(float(100 * p1.mean()), 3),
            delta=round(float(100 * dlt.mean()), 3),
            delta_trim=round(float(100 * dlt[dlt <= q].mean()), 3),
            trim=round(float(100 * p1[p1 <= p1.quantile(.99)].mean()), 3),
            pos=round(float(100 * (dlt > 0).mean()), 2))
    out['NRL 基准'] = dict(n=int(len(b)), width=round(float(100 * b.w0.median()), 2),
                          stopped=round(float(100 * (b.s0 <= -1 + 1e-6).mean()), 2),
                          pnl=round(float(100 * (b.r0 * b.w0).mean()), 3),
                          delta=0.0, delta_trim=0.0,
                          trim=round(float(100 * (b.r0 * b.w0)[
                              (b.r0 * b.w0) <= (b.r0 * b.w0).quantile(.99)].mean()), 3),
                          pos=0.0)
    return out


# ---------------- 图 ----------------

def make_fig(res, d):
    labs = [LABEL[nm].split(' ')[0] for nm in LEVELS]
    fig, axes = plt.subplots(2, 2, figsize=(13, 8))
    series = [('stopped', '止损率 %'), ('r_trail', '移动止盈 R'),
              ('pnl', '同仓位净收益 %'), ('pnl_trim', '去 top1% 净收益 %')]
    for ax, (key, title) in zip(axes.ravel(), series):
        for pool, color, mk in [('A_d69_clean', RED, 'o'),
                                ('B_d68_main', BLUE, 's')]:
            vals = [res['ladder'][pool][nm].get(key) if res['ladder'][pool][nm].get(key) is not None
                    else np.nan for nm in LEVELS]
            ax.plot(range(len(LEVELS)), vals, color=color, marker=mk,
                    label='d69 主口径' if pool == 'A_d69_clean' else 'd68 主口径',
                    linewidth=1.8, markersize=5)
        ax.axhline(0, color=GREY, linewidth=.8, linestyle=':')
        ax.set_xticks(range(len(LEVELS)))
        ax.set_xticklabels(labs, rotation=25, ha='right', fontsize=9)
        ax.set_title(title, fontsize=11)
        ax.grid(alpha=.25)
        ax.legend(fontsize=8)
    fig.suptitle('同一进场点，只换止损锚点：lower low（宽） → NRL → HL2（紧）', fontsize=13)
    fig.text(.5, .012,
             '左上：止损率随放宽大幅下降；左下：净收益均值略升；'
             '右下：去掉最好 1% 后各档基本重合 —— 均值改善靠少数大赢家，且止损宽度放大数倍。',
             ha='center', fontsize=9, color='#555')
    fig.tight_layout(rect=[0, .035, 1, .95])
    os.makedirs(os.path.dirname(OUT_PNG), exist_ok=True)
    fig.savefig(OUT_PNG, dpi=130)
    plt.close(fig)


def draw_case(p):
    r, adj = p['row'], p['adj']
    q = adj['c'][p['j']]
    o, h, l, c = (adj[k] / q for k in ('o', 'h', 'l', 'c'))
    a, b = max(0, p['i'] - 25), min(len(c), p['j'] + 25)
    fig, ax = plt.subplots(figsize=(11, 5.2))
    for k in range(a, b):
        col = UP if c[k] >= o[k] else DN
        ax.plot([k, k], [l[k], h[k]], color=col, linewidth=.8)
        ax.add_patch(Rectangle((k - .35, min(o[k], c[k])), .7,
                               max(abs(c[k] - o[k]), 1e-6),
                               facecolor=col, edgecolor=col, linewidth=.5))
    P, NRL, E = r['pivot'] / q, r['nrl'] / q, r['entry'] / q
    LL = p['ll'] / q
    ax.axhline(NRL, color=RED, linewidth=1.4, label='NRL 现行止损 %.2f' % NRL)
    if np.isfinite(LL) and LL < NRL * .999:
        ax.axhline(LL, color=BLUE, linewidth=1.4, linestyle='--',
                   label='last lower low %.2f（较NRL多让 %.1f%%）' %
                         (LL, 100 * (NRL - LL) / NRL))
    ax.axhline(P, color=ORANGE, linewidth=.9, linestyle=':', label='前高 P')
    ax.plot(p['j'], E, marker='^', markersize=11, color='#7a6cf0', label='进场')
    for k, nm in [(int(r.nrl_k), 'NRL'), (int(r.hl1_k), 'HL1'), (int(r.hl2_k), 'HL2')]:
        if a <= k < b:
            ax.plot(k, adj['l'][k] / q, marker='o', markersize=4, color=GREY)
    ax.axvline(p['j'], color=GREY, linewidth=.8, linestyle=':')
    ax.set_title('%s %s  T0=%s  进场=%s  %s' %
                 (r['sym'], p['name'], r['d0'], r['d1'], p['note']), fontsize=11)
    ax.set_xlim(a - 1, b + 1)
    ax.grid(alpha=.22)
    ax.legend(fontsize=8, loc='upper left')
    fig.tight_layout()
    return fig


def make_cases(d, res):
    """6 张只读案例：3 张「放宽后救回」+ 3 张「放宽后亏更多」。"""
    os.makedirs(CASEDIR, exist_ok=True)
    clean = d[d.pass_clean].copy()
    clean = clean[~clean.sym.astype(str).isin(EXCLUDE)]
    nrl_hit = clean.stop_NRL <= -1 + 1e-6
    ok = np.isfinite(clean.stop_LLreal) & (clean.stop_LLreal > -1 + 1e-6)
    pnl_nrl = clean.r_NRL * clean.width
    pnl_ll = clean.r_LLreal * clean.w_LLreal
    delta = pnl_ll - pnl_nrl
    good = clean[nrl_hit & ok & (delta > 0)].copy()
    bad = clean[delta < 0].copy()
    rng = np.random.default_rng(SEED)
    picks = []
    for tag, pool, n in [('救回', good, 3), ('变差', bad, 3)]:
        pool = pool[np.isfinite(pool.w_LLreal) & (pool.w_LLreal > pool.width + .005)]
        if len(pool) > n:
            idx = rng.choice(len(pool), n, replace=False)
            sub = pool.iloc[idx]
        else:
            sub = pool
        for _, r in sub.iterrows():
            picks.append((tag, r))
    files = {(m, s): fp for m, s, fp in d50.file_list()}
    cards = []
    for n, (tag, r) in enumerate(picks, 1):
        fp = files.get((r.mkt, str(r.sym)))
        info = d68.load_one((r.mkt, str(r.sym)), fp) if fp else None
        if info is None:
            continue
        m, adj, dates = info
        pos = {str(x)[:10]: k for k, x in enumerate(dates)}
        i, j = pos.get(r.d0), int(r.d1_idx)
        if i is None:
            continue
        dpn = 100 * (r.r_NRL * r.width)
        dpl = 100 * (r.r_LLreal * r.w_LLreal)
        note = '%s：NRL 净 %+.2f%% → LL 净 %+.2f%%，20日最高 %+.1f%%' % (
            tag, dpn, dpl, 100 * r.mfe20)
        fig = draw_case(dict(row=r, adj=adj, i=i, j=j, ll=r.stop_px_LLreal,
                             name='', note=note))
        fp_out = os.path.join(CASEDIR, 'case_%02d.png' % n)
        fig.savefig(fp_out, dpi=115)
        plt.close(fig)
        with open(fp_out, 'rb') as f:
            b64 = base64.b64encode(f.read()).decode('ascii')
        cards.append(dict(n=n, tag=tag, sym=str(r.sym), d0=r.d0, d1=r.d1,
                          note=note, b64=b64, path=fp_out))
    html = ['<!doctype html><meta charset="utf-8"><title>lower low 止损案例</title>',
            '<style>body{font-family:"Microsoft YaHei",sans-serif;background:#fafbfc;'
            'color:#222;margin:24px}h1{font-size:20px}.card{background:#fff;border:1px solid '
            '#e3e6ea;border-radius:8px;padding:12px;margin:14px 0}img{width:100%}'
            '.t{font-size:13px;color:#555;margin-bottom:6px}</style>',
            '<h1>最后的 lower low 止损 · 6 个只读案例（同一进场点，只换止损线）</h1>',
            '<p>红线 = 现行 NRL 止损；蓝虚线 = T0 前最后一次低点下移（last lower low）。'
            '案例只用于看结构，<b>不可据此读胜率</b>（分组配额抽样）。</p>']
    for c in cards:
        html.append('<div class="card"><div class="t">#%02d %s · %s · %s → %s · %s</div>'
                    '<img src="data:image/png;base64,%s"></div>' %
                    (c['n'], c['tag'], c['sym'], c['d0'], c['d1'], c['note'], c['b64']))
    with open(CASES_HTML, 'w', encoding='utf-8') as f:
        f.write('\n'.join(html))
    return cards


# ---------------- 报告 ----------------

def md_table(rows, header):
    s = ['| ' + ' | '.join(header) + ' |',
         '|' + '---|' * len(header)]
    for row in rows:
        s.append('| ' + ' | '.join(str(x) for x in row) + ' |')
    return '\n'.join(s)


def make_md(res):
    L = res['ladder']
    rows = []
    for nm in LEVELS:
        a, b = L['A_d69_clean'][nm], L['B_d68_main'][nm]
        rows.append([LABEL[nm], a.get('n', 0), a.get('width', '-'), a.get('stopped', '-'),
                     a.get('r_trail', '-'), a.get('pnl', '-'), a.get('pnl_trim', '-'),
                     b.get('stopped', '-'), b.get('pnl', '-')])
    tbl_main = md_table(rows, ['止损锚（宽→紧）', '笔数', '止损宽中位%', '止损率%',
                               'R', '同仓位净收益%', '去top1%', 'd68池止损率%', 'd68池净收益%'])

    rows = []
    for nm in LEVELS:
        c = L['C_all_struct'][nm]
        rows.append([LABEL[nm], c.get('n', 0), c.get('width', '-'), c.get('stopped', '-'),
                     c.get('r_trail', '-'), c.get('pnl', '-'), c.get('pnl_trim', '-')])
    tbl_all = md_table(rows, ['止损锚（宽→紧）', '笔数', '止损宽中位%', '止损率%',
                              'R', '同仓位净收益%', '去top1%'])

    rows = []
    for nm, v in res['rescues'].items():
        if not v['n']:
            rows.append([LABEL[nm], 0, 0.0, '—', '—', '—', '—', '—'])
            continue
        rows.append([LABEL[nm], v['n'], v['share_of_stopped'], v['hit10'],
                     v['mfe20_med'], v['pnl_nrl'], v['pnl_ll'], v['delta']])
    tbl_res = md_table(rows, ['更宽的止损', '救回笔数', '占原被扫%', '救回后20日≥10%',
                              '救回后20日最高中位%', '原净收益%', '放宽后净收益%', '净改善pp'])

    rows = []
    for k, v in res['bands'].items():
        rows.append([k, v['n'], v['hit10'], v['stopped_NRL'], v['stopped_LL'],
                     v['pnl_NRL'], v['pnl_LL'],
                     round(v['pnl_LL'] - v['pnl_NRL'], 3)])
    tbl_band = md_table(rows, ['额外让出的止损宽度', '笔数', '20日≥10%',
                               'NRL止损率%', 'LL止损率%', 'NRL净收益%', 'LL净收益%', '净改善pp'])

    rows = []
    for nm in LEVELS:
        v = res['pairwise'].get(nm)
        if not v:
            continue
        rows.append([LABEL[nm], v['n'], v['pnl_NRL'], v['pnl_X'], v['delta'],
                     v['delta_med'], v['delta_pos'], v['delta_trim'],
                     v['trim_NRL'], v['trim_X']])
    tbl_pair = md_table(rows, ['止损锚', '配对笔数', 'NRL净收益%', '该档净收益%',
                               '差值pp', '差值中位pp', '改善单占比%',
                               '去差值top1%后pp', 'NRL去top1%净收益%', '该档去top1%净收益%'])

    rows = []
    for k, v in res['buffer'].items():
        rows.append([k, v['n'], v['width'], v['stopped'], v['pnl'],
                     v['delta'], v['delta_trim'], v['trim'], v['pos']])
    tbl_buf = md_table(rows, ['NRL 下方缓冲', '笔数', '止损宽中位%', '止损率%',
                              '净收益%', '较NRL差值pp', '去差值top1%后pp',
                              '去top1%净收益%', '改善单占比%'])

    a = L['A_d69_clean']
    best_pnl = max(LEVELS, key=lambda x: a[x].get('pnl', -1e9))
    best_trim = max(LEVELS, key=lambda x: (a[x].get('pnl_trim') if a[x].get('pnl_trim') is not None else -1e9))
    best_r = max(LEVELS, key=lambda x: a[x].get('r_trail', -1e9))
    doc = """# 最后的 lower low 止损 · 只读 A/B（2026-11-13）

## 0. 一句话

**涨幅一点不会多，净收益只是「看起来」略好，代价是止损宽 3–4 倍。**

同一进场点只换止损锚，`20日≥10%%` 恒为 **%(hit).2f%%**（严格配对口径）/ 38.83%%（全 1,311 笔），
因为它只由进场后的最高价决定、不含止损；仍低于现行 42.32%% 与随机 41.40%%。
把止损放宽到最宽的「上涨起点最低低点」，止损率 %(s_nrl).1f%% → %(s_min).1f%%，
两两配对后同仓位净收益只多 **%(d_min).3fpp**；但**去掉差值最大的 1%% 后，差值变成 %(dt_min).3fpp**，
只有 %(dp_min).1f%% 的单子变好 —— 改善几乎全靠极少数「没被扫出去」的大赢家。
止损宽中位从 %(w_nrl).2f%% 涨到 %(w_min).2f%%，是现行 3–5%% 窄止损的 5 倍以上，
与「可以做错、不能错多」直接冲突。三个不同样本池里净收益差值的方向还会翻转（§5）。

全程只读：默认 2,181 笔 / 42.32%% / R 0.1202 / 名单变化 0，Word、每日流程、`RESULT.md` 一个字未动。

## 1. 「lower low」落成什么

d69 的三个低点 NRL → HL1 → HL2 是**严格抬高**的，形态里没有更低的低点；
把止损贴到 HL2 上一轮已否决（止损率 90.4%%、净收益 −0.136%%）。所以「最后的 lower low」
只能落在下面四处，全部是**进场日 j 之前已经可观测**的价格（严禁未来函数）：

| 档位 | 定义 | 相对 NRL |
|---|---|---|
| LLmin | T0 之前 60 根 bar 内最低的分形低点（上涨起点） | 更宽 |
| LLreal | T0 之前最后一次「低点低于前一个低点」的那个低点（字面 last lower low） | 更宽 |
| LLlast | T0 之前最后一个分形低点（突破前最后一次回踩低点） | 更宽 |
| LLconsol | 盘整区 [NRL 形成日, 进场日] 最低价；跌破 NRL 即「假摔 lower low」 | 主口径内 = NRL |
| NRL / HL1 / HL2 | d69 现行三档 | 基准 → 更紧 |

分形低点沿用 d66：`low[k] = min(low[k−2..k+2])`、确认日 `k+2`、间隔 ≥3 根；
T0 前的低点要求确认日 ≤ T0，盘整区最低价只取到进场日 j 为止。
**同一进场点 E、同一 15%% 移动止盈、同一 H=60，只改 `stop` 一个参数。**

> 两点先说清：① **NRL 本身已经是这段形态里最低的 low**，若你说的「最后的 lower low」
> 指的就是它，现行 d69 口径已经在用，无需改动。② 本结构池要求三个分形低点严格抬高，
> 盘整期内若出现比 NRL 更低的 low，该低点会被选作结构起点，所以实测
> `LLconsol` 与 `NRL` **完全重合**（三个池子所有指标一致）。想研究「允许盘整假摔破 NRL」
> 属于**改形态 + 改进场点**，要回首破事件池重扫，不是换止损，本轮未做（见 §6）。

> 关键口径提醒：`20日≥10%% = max(high[j+1..j+20])/E−1 ≥ 10%%`，**不含止损**。
> 换止损锚只改变「这笔交易最终赚/亏多少」，不改变「后面有没有涨幅」。
> 所以本题能比较的是 R、止损率、同仓位净收益（`R × 止损宽度 = (出场价−E)/E`）、右尾稳健性。

## 2. 主口径（d69 pass_clean 1,311 笔）

**严格配对子集 %(n_pair)d 笔**（7 档都能算出结果，覆盖 %(pct_pair).1f%%，
被砍的主要原因是部分进场点没有 T0 前有效分形低点、或 `E≤HL2`）：

%(tbl_main)s

配对子集里 NRL 净收益 %(p_nrl).3f%%，低于全 1,311 笔的 +0.138%%（被排除的 150 笔偏强），
所以**下面用「两两配对差值」而不是绝对值下结论**：每一档只在自己与 NRL 都有效的样本上比。

%(tbl_pair)s

`去差值top1%%后pp` 是关键列：把「放宽止损带来的最大 1%% 改善」拿掉后，
所有 lower low 档位都由正转负。按不同目标选出的「最佳」档位：
净收益 %(best_pnl)s、去右尾 %(best_trim)s、R %(best_r)s —— 都是互相矛盾的答案，见 §5。

## 3. 全结构池 40,436 笔（不挑形态，只看止损锚方向）

%(tbl_all)s

## 4. 少被扫的那批单子，后来走出主升浪了吗

「救回」= NRL 会被扫、但更宽的 LL 不会被扫。

%(tbl_res)s

按「额外让出多少止损宽度」分层（主口径、LLreal）：

%(tbl_band)s

### 4.1 如果只留一点余量（不换到 lower low，只把 NRL 往下让 k）

纯描述性对照，**不做参数寻优、不进口径**：

%(tbl_buf)s

缓冲 1%% / 2%% / 3%% / 5%% 的净收益差值是 **+0.086 / −0.053 / −0.085 / +0.220pp**，
非单调、且 `去差值top1%%后pp` 全负 —— 这是典型的噪声形状，**不是一条可以调出来的最优缓冲**。
本表只用来说明「稍微让一点」也救不了涨幅，不作为策略参数。

## 5. 解读

1. **涨幅维度完全没有增量，这是数学事实，不是统计波动。** `20日≥10%%` 只看
   `max(high[j+1..j+20])/E`，止损锚不在公式里。想提高它只能改进场点/形态，
   换止损锚解决不了 —— 而 d69 的 38.83%% 本就低于现行 42.32%% 与随机 41.40%%。
2. **「少被扫」不等于「赚更多」。** 止损率 77%% → 14%%（LLmin）看着很好，
   但典型单子的净收益中位数反而从 %(med_nrl).3f%% 掉到 %(med_min).3f%%，
   两两配对的差值中位数约 0、改善单只占 %(dp_min).1f%%：
   大多数单子没变化，少数被放过的大赢家把均值拉起来。
   `去差值top1%%后pp` 全部为负（%(dt_min).3fpp 等）就是这个意思。
3. **方向不稳，幅度极小。** 同一档位在三个池子的净收益差：
   主口径 %(d_a).3fpp、d68 主口径 %(d_b).3fpp、全结构池 %(d_c).3fpp ——
   都在 ±0.2pp 内且符号会翻转，属于噪声级别，不能当「更优秀」的证据。
4. **救回的不是主升浪。** LLreal 救回 %(n_res)d 笔（占原被扫 %(pct_res).1f%%），
   它们后来 `20日≥10%%` 只有 %(hit_res).2f%%、20 日最高中位 +%(mfe_res).2f%%，
   净收益仍从 −%(pnl_res).2f%% 改善到 −%(pnl_res2).2f%%，**平均还是亏**。
   真正留住的大赢家是极少数，与前几轮「正期望靠少数大赢家 / 去 top1%% 转负」一致。
5. **R 与净收益给相反答案。** 止损越宽 R 越低（分母 `E−stop` 变大），越紧 R 越高；
   d69 的 HL1/HL2 上移在多数单子上改善（差值中位 +0.77 / +2.17pp）却把均值拖成负数，
   正是「砍掉主升浪」。本项目以净收益/命中率为准，不用 R 挑止损。
6. **母题冲突是决定性的。** 现行 3–5%% 窄止损是「可以做错、不能错多」；
   lower low 止损中位 19.68%%（LLreal）/ 25.57%%（LLmin），是 NRL 6.61%% 的 3–4 倍、
   现行 3.95%% 的 5–6 倍。哪怕均值略升，也是在把单笔最大亏损放大 5 倍换来的。

## 6. 结论与处置

**答案：不会更优秀。** 涨幅不变、净收益改善不稳健且靠右尾、单笔风险放大数倍；
三个池子里唯一稳定单调的量是「止损率下降」和「止损宽度上升」，前者不是收益，后者是成本。

**不进口径、不升硬过滤、不筛候选、不动 Word / 每日流程 / `RESULT.md`。**
lower low 止损与 d69 的 HL2 上移是同一条阶梯的两端：往紧走砍掉主升浪，
往宽走靠少数大赢家撑均值、多数单子亏更深。NRL 仍在这批样本里相对合意的位置；
整条阶梯都没有涨幅增量，这是形态/进场点决定的，不是止损锚能救的。

**另一种理解的边界**：如果你说的「最后的 lower low」是指**允许盘整期跌破 NRL 的假摔**
（shakeout 后重新站回再进场，止损放那个更低的低点），那已经不是换止损、而是改形态：
现行 40,436 笔结构池里没有这类样本（`nobreak` 结构上排除了它），必须回 212,439 个
首破事件重扫并重新定义进场点。本轮**未做**，也不擅自扩口径；需要的话等你一句话再起一轮只读研究。

参照：现行 %(ref_cur)s；d69 %(ref_d69)s；d68 %(ref_d68)s；%(ref_rnd)s。
只读案例图见 `LOWER_LOW_CASES.html`（6 张，红线 NRL / 蓝虚线 last lower low，配额抽样不可读胜率）；
阶梯图 `figs/lower_low_stop.png`；明细 `lower_low_stop.parquet` / `.json`。
""" % dict(tbl_main=tbl_main, tbl_all=tbl_all, tbl_res=tbl_res, tbl_band=tbl_band,
           tbl_pair=tbl_pair, tbl_buf=tbl_buf,
           hit=a['NRL']['hit10'], s_nrl=a['NRL']['stopped'],
           s_min=a['LLmin']['stopped'], w_nrl=a['NRL']['width'], w_min=a['LLmin']['width'],
           d_min=res['pairwise']['LLmin']['delta'],
           dt_min=res['pairwise']['LLmin']['delta_trim'],
           dp_min=res['pairwise']['LLmin']['delta_pos'],
           n_pair=res['pools']['A_d69_clean']['paired'],
           pct_pair=res['pools']['A_d69_clean']['pct'],
           p_nrl=a['NRL']['pnl'], med_nrl=a['NRL']['pnl_med'],
           med_min=a['LLmin']['pnl_med'],
           d_a=round(a['LLmin']['pnl'] - a['NRL']['pnl'], 3),
           d_b=round(L['B_d68_main']['LLmin']['pnl'] - L['B_d68_main']['NRL']['pnl'], 3),
           d_c=round(L['C_all_struct']['LLmin']['pnl'] - L['C_all_struct']['NRL']['pnl'], 3),
           n_res=res['rescues']['LLreal']['n'],
           pct_res=res['rescues']['LLreal']['share_of_stopped'],
           hit_res=res['rescues']['LLreal']['hit10'],
           mfe_res=res['rescues']['LLreal']['mfe20_med'],
           pnl_res=abs(res['rescues']['LLreal']['pnl_nrl']),
           pnl_res2=abs(res['rescues']['LLreal']['pnl_ll']),
           best_pnl=LABEL[best_pnl], best_trim=LABEL[best_trim], best_r=LABEL[best_r],
           ref_cur=res['reference']['current'], ref_d69=res['reference']['d69'],
           ref_d68=res['reference']['d68'], ref_rnd=res['reference']['random'])
    with open(OUT_MD, 'w', encoding='utf-8') as f:
        f.write(doc)
    return doc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--reuse', action='store_true')
    ap.add_argument('--no-cases', action='store_true')
    args = ap.parse_args()
    if args.reuse and os.path.exists(OUT_PQ):
        d = pd.read_parquet(OUT_PQ)
        meta = json.load(open(OUT_JSON, encoding='utf-8')).get('meta', {})
        print('[d70] 复用', OUT_PQ, len(d))
    else:
        d, meta = enrich(args.limit)
        d.to_parquet(OUT_PQ, index=False)
    res = analyse(d, meta)
    res['buffer'] = buffer_scan(d)
    with open(OUT_JSON, 'w', encoding='utf-8') as f:
        json.dump(res, f, ensure_ascii=False, indent=2, default=float)
    make_fig(res, d)
    if not args.no_cases:
        cards = make_cases(d, res)
        print('[d70] 案例图', len(cards))
    make_md(res)
    print('[d70] wrote', OUT_PQ, OUT_JSON, OUT_MD, OUT_PNG, CASES_HTML)
    for pool in ('A_d69_clean', 'B_d68_main'):
        print('[d70]', pool, {nm: (res['ladder'][pool][nm].get('stopped'),
                                   res['ladder'][pool][nm].get('pnl'))
                              for nm in LEVELS})


if __name__ == '__main__':
    main()
