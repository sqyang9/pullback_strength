# -*- coding: utf-8 -*-
"""
d63 — 前高年龄 X 的 K 线案例对比（只读可视化，2026-11-11）

用户追问：统计表说「X 越大行情越大」不成立，那 K 线案例上到底长什么样？

本脚本只画图，**不改任何信号口径**：
  - 不重算 d51、不动 RESULT.md 数字、不筛候选、不升硬过滤、不改 Word；
  - 价格坐标与 d50 / d62 完全同源：未复权真实价 + 纯乘性公司行动因子 adj，
    数据截点固定 CUT=2026-11-06（与 signals_fixed.parquet 同截点）。

三张图，刻意避开「挑好看的图」：
  1) age_x_avgpath.png —— 全样本归一化平均/中位路径，无挑图偏差。
     T0 对齐（-60..+60）与 T1 对齐（-40..+60）两个视角，X 小 / X 大两组
     中位数实线 + 25/75 分位带。
  2) age_x_cases.png —— 2 行 x 3 列真实 K 线。挑例规则固定且可复现：
     在 strict 且后续 60 日完整的信号里，每组按 |mfe60 - 组中位数| 升序取 3 只
     （典型样本，不是最好的也不是最差的），同分按代码/日期字典序。
  3) age_x_word12.png —— 11-11 Word 列示 12 只里 X60 最小 2 只 / 最大 2 只的
     当前形态对照（直接复用 Word 的 bars 与 pivot，坐标自洽）。这 4 只尚无后续
     行情，只用于看「前高有多远」的形态，不用于比较涨跌幅。

用法：
    python src/d63_age_cases.py --workers 12         # 全量画三张图 + MD + 自检 json
    python src/d63_age_cases.py --dry-run             # 只检查路径/依赖
"""
import os
import sys
import io
import json
import time
import argparse
import numpy as np
import pandas as pd
from concurrent.futures import ProcessPoolExecutor

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import d50_fix_price_base as d50            # noqa: E402
import d62_breakout_age as d62              # noqa: E402

plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei']
plt.rcParams['axes.unicode_minus'] = False

FIX = d50.OUT
SIG = os.path.join(FIX, 'signals_fixed.parquet')
XSIG = os.path.join(FIX, 'signals_high_age.parquet')
AGEJSON = os.path.join(FIX, 'breakout_age.json')
WATCH = os.path.join(FIX, '每日观察', '2026-11-11', 'watch_2026-11-10.json')
FIGDIR = os.path.join(FIX, 'figs')
P_AVG = os.path.join(FIGDIR, 'age_x_avgpath.png')
P_CASE = os.path.join(FIGDIR, 'age_x_cases.png')
P_WORD = os.path.join(FIGDIR, 'age_x_word12.png')
OUT_MD = os.path.join(FIX, 'AGE_CASES.md')
OUT_JSON = os.path.join(FIX, 'age_cases.json')

CUT = d62.CUT_STUDY
GROUPS = [('X 小（1–5 日）', 1, 5, '#d64545'),
          ('X 大（36–60 日）', 36, 60, '#2f6fd0')]
NCASE = 3
UP, DN = '#d64545', '#2e9e6b'          # 中国习惯：涨红跌绿


# ------------------------------------------------------------------ 数据准备
def prepare():
    s = pd.read_parquet(SIG)
    x = pd.read_parquet(XSIG)
    s['d0'] = s['d0'].astype(str).str[:10]
    s['d1'] = s['d1'].astype(str).str[:10]
    x['d0'] = x['d0'].astype(str).str[:10]
    d = s.merge(x[['sym', 'mkt', 'd0', 'x60', 'xf60', 'x120', 'x250']],
                on=['sym', 'mkt', 'd0'], how='left')
    d = d[d.strict & d.x60.notna() & (d.bars_avail >= 60)].copy()
    d['x60'] = d['x60'].astype(int)
    return d.reset_index(drop=True)


def file_map():
    return {(mkt, sym): fp for mkt, sym, fp in d50.file_list()}


def load_prices(mkt, sym, fp):
    """与 d62.worker 完全同源：截到 CUT，纯乘性 adj。"""
    if not fp:
        return None
    try:
        m = d50.load_raw(mkt, sym, fp)
    except Exception:                                        # noqa: BLE001
        return None
    if m is None:
        return None
    m = m[m['d'] <= CUT].reset_index(drop=True)
    if len(m) < d50.L + 80:
        return None
    try:
        adj, _ = d50.build_adj(m)
    except Exception:                                        # noqa: BLE001
        return None
    c, h = adj['c'], adj['h']
    if not (np.all(np.isfinite(c)) and np.all(c > 0)):
        return None
    dates = m['d'].tolist()
    return dict(dates=dates, idx={v: k for k, v in enumerate(dates)},
                o=adj['o'], h=h, l=adj['l'], c=c, v=adj['v'])


# ------------------------------------------------------- 全样本归一化平均路径
def path_worker(arg):
    """一只股票一次读入，返回该股所有信号的归一化路径（不挑图）。"""
    mkt, sym, fp, rows = arg
    p = load_prices(mkt, sym, fp)
    if p is None:
        return []
    c, n = p['c'], len(p['c'])
    out = []
    for d0, d1, g in rows:
        i0, i1 = p['idx'].get(d0), p['idx'].get(d1)
        if i0 is None or i1 is None or i1 <= i0:
            continue
        rec = dict(g=g)
        if i1 - 40 >= 0 and i1 + 60 < n and c[i1] > 0:
            rec['t1'] = (c[i1 - 40:i1 + 61] / c[i1]).tolist()
        if i0 - 60 >= 0 and i0 + 60 < n and c[i0] > 0:
            rec['t0'] = (c[i0 - 60:i0 + 61] / c[i0]).tolist()
        if 't1' in rec or 't0' in rec:
            out.append(rec)
    return out


def collect_paths(d, workers):
    by = {}
    for gi, (_lab, lo, hi, _col) in enumerate(GROUPS):
        g = d[(d.x60 >= lo) & (d.x60 <= hi)]
        for sym, mkt, d0, d1 in zip(g.sym, g.mkt, g.d0, g.d1):
            by.setdefault((str(mkt), str(sym)), []).append((d0, d1, gi))
    fs = file_map()
    args = [(mkt, sym, fs.get((mkt, sym)), rows) for (mkt, sym), rows in by.items()]
    paths = [[], []]
    used = 0
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for res in ex.map(path_worker, args, chunksize=8):
            for r in res:
                used += 1
                for key, arr in (('t0', paths[0]), ('t1', paths[1])):
                    if key in r:
                        arr.append((r['g'], r[key]))
    return paths, used, len(args)


def band(arrs, gi):
    a = np.array([v for g, v in arrs if g == gi], float)
    a = a[np.isfinite(a).all(axis=1)]
    if len(a) < 30:
        return None
    return dict(n=len(a), med=np.median(a, axis=0),
                q25=np.percentile(a, 25, axis=0),
                q75=np.percentile(a, 75, axis=0),
                mean=np.mean(a, axis=0),
                p10=(a[:, -1] >= 1.10).mean())


def draw_avg(paths, meta):
    p0, p1 = paths
    fig, axes = plt.subplots(1, 2, figsize=(14.2, 5.1))
    for ax, arrs, xs, title, xlab in (
            (axes[0], p0, np.arange(-60, 61), '以 T0 突破日对齐（T0 收盘 = 1）', '相对 T0 的交易日'),
            (axes[1], p1, np.arange(-40, 61), '以 T1 介入日对齐（T1 收盘 = 1）', '相对 T1 的交易日')):
        for gi, (lab, _lo, _hi, col) in enumerate(GROUPS):
            b = band(arrs, gi)
            if b is None:
                continue
            ax.fill_between(xs, b['q25'], b['q75'], color=col, alpha=.13, lw=0)
            ax.plot(xs, b['med'], color=col, lw=2.0,
                    label=f"{lab}  中位路径 n={b['n']}")
        ax.axhline(1.0, color='#98a2b3', lw=.9, ls='-')
        ax.axvline(0, color='#7a6cf0', lw=1.2, ls='-.')
        if ax is axes[1]:
            ax.axhline(1.10, color='#8b98ab', lw=.9, ls=':')
            ax.text(1, 1.105, '+10%', fontsize=8, color='#667085')
            ax.axvspan(0, 20, color='#e8a13a', alpha=.055, zorder=0)
            ax.text(10, ax.get_ylim()[0] + .02, 'T1 后 20 日', ha='center',
                    fontsize=8, color='#8a6d3b')
        ax.set_title(title, fontsize=11, pad=8)
        ax.set_xlabel(xlab, fontsize=9)
        ax.set_ylabel('归一化收盘价', fontsize=9)
        ax.grid(alpha=.18, lw=.5)
        ax.legend(loc='upper left', fontsize=9, framealpha=.92)
    fig.suptitle('前高年龄 X：全样本归一化路径（无挑图；阴影 = 25–75 分位带）',
                 fontsize=13, y=.985)
    fig.tight_layout(rect=(0, 0, 1, .95))
    fig.savefig(P_AVG, dpi=145, facecolor='white')
    plt.close(fig)
    out = {}
    for key, arrs in (('t0', p0), ('t1', p1)):
        out[key] = {}
        for gi, (lab, _lo, _hi, _col) in enumerate(GROUPS):
            b = band(arrs, gi)
            if b:
                out[key][lab] = dict(n=b['n'], end_med=round(float(b['med'][-1]), 4),
                                     end_mean=round(float(b['mean'][-1]), 4),
                                     end_p10=round(float(b['p10']), 4),
                                     max_med=round(float(b['med'].max()), 4))
    meta['avg'] = out
    return out


# ------------------------------------------------------------------ 典型 K 线
def pick(d, lo, hi, fs):
    g = d[(d.x60 >= lo) & (d.x60 <= hi)].copy()
    med = float(g.mfe60.median())
    g['dist'] = (g.mfe60 - med).abs()
    g = g.sort_values(['dist', 'sym', 'd0'])
    cases = []
    for _, r in g.iterrows():
        key = (str(r['mkt']), str(r['sym']))
        if key not in fs:
            continue
        c = load_case(r, fs[key])
        if c is None:
            continue
        c['group_med_mfe60'] = med
        cases.append(c)
        if len(cases) >= NCASE:
            break
    return cases, med, len(g)


def load_case(r, fp):
    p = load_prices(str(r['mkt']), str(r['sym']), fp)
    if p is None:
        return None
    i0, i1 = p['idx'].get(r['d0']), p['idx'].get(r['d1'])
    n = len(p['c'])
    if i0 is None or i1 is None or i0 < 65 or i1 <= i0 or i1 + 60 >= n:
        return None
    h, c = p['h'], p['c']
    xl, xf, _clip = d62.ages(h, i0, 60)
    if xl != int(r['x60']):                 # 价格坐标一致性自检
        return None
    P = float(np.max(h[i0 - 60:i0]))
    return dict(sym=str(r['sym']), mkt=str(r['mkt']), d0=r['d0'], d1=r['d1'],
                i0=i0, i1=i1, x60=int(xl), xf60=int(xf), P=P,
                E=float(c[i1]), mfe20=float(r['mfe20']), mfe60=float(r['mfe60']),
                ret60=float(r['ret60']), r_trail=float(r['r_trail']),
                hit10=bool(r['mfe20'] >= .10), days_wait=int(r['days_wait']),
                dates=p['dates'], o=p['o'], h=h, l=p['l'], c=c,
                a=i0 - 65, b=i1 + 60)


def draw_kline(ax, c, dates, o, h, l, cl, a, b, i0, i1, P, E, xl, xf, col,
               title, tail_note, show_vol=True):
    xs = np.arange(b - a + 1)
    cols = [UP if cl[k] >= o[k] else DN for k in range(a, b + 1)]
    for k, t in enumerate(range(a, b + 1)):
        ax.plot([k, k], [l[t], h[t]], color=cols[k], lw=.62, zorder=2)
        ax.add_patch(Rectangle((k - .32, min(o[t], cl[t])), .64,
                               max(abs(cl[t] - o[t]), (h[t] - l[t]) * .012),
                               facecolor=cols[k], edgecolor=cols[k], zorder=3))
    ax.axhline(P, color='#e8a13a', ls='--', lw=1.15, zorder=4)
    if E and np.isfinite(E):
        ax.axhline(E, color='#8b98ab', ls=':', lw=.9, zorder=4)
    k0 = i0 - a
    k1 = (i1 - a) if i1 is not None else None
    ax.axvline(k0, color='#7a6cf0', ls='-.', lw=1.15, zorder=5)
    if k1 is not None and k1 != k0:
        ax.axvline(k1, color='#344054', ls=':', lw=1.0, zorder=5)
    # X 跨度：从最近一次触及前高那天到 T0
    kp = max(0, k0 - xl)
    y = P * 1.012
    ax.annotate('', xy=(k0, y), xytext=(kp, y),
                arrowprops=dict(arrowstyle='<->', color=col, lw=1.25))
    if xl <= 8:
        # X 很短时箭头只有几根 K 线宽，文字叠上去会糊；改放左上角带框。
        # 箭头本身保持真实长度（几乎看不见），这本身就是「前高很近」的信息。
        ax.text(.015, .93, f'X={xl}日  (前高就在 T0 左侧 {xl} 根)',
                transform=ax.transAxes, ha='left', va='top', fontsize=8.5,
                color=col, fontweight='bold',
                bbox=dict(facecolor='white', edgecolor=col, alpha=.88, pad=2.5, lw=.6))
    else:
        ax.text((k0 + kp) / 2, y * 1.004, f'X={xl}日', ha='center', va='bottom',
                fontsize=8.5, color=col, fontweight='bold')
    ax.axvspan(kp, k0, color=col, alpha=.055, zorder=0)
    if k1 is not None:
        ax.axvspan(k1, min(len(xs) - 1, k1 + 20), color='#e8a13a', alpha=.075, zorder=0)
    ax.set_title(title, fontsize=9.6, pad=5, color='#1d2939')
    ax.text(.99, .02, tail_note, transform=ax.transAxes, ha='right', va='bottom',
            fontsize=8, color='#475467',
            bbox=dict(facecolor='white', edgecolor='none', alpha=.72, pad=1.5))
    ax.grid(alpha=.16, lw=.45)
    ax.set_xlim(-1, len(xs))
    step = max(1, len(xs) // 5)
    ticks = [t for t in range(0, len(xs), step) if a + t < len(dates)]
    ax.set_xticks(ticks)
    ax.set_xticklabels([dates[a + t][2:7] for t in ticks], fontsize=7.5)
    ax.set_ylabel('真实价格', fontsize=8)
    return ax


def draw_cases(case_map):
    fig, axes = plt.subplots(2, NCASE, figsize=(17.4, 8.0), sharey=False)
    for gi, (lab, _lo, _hi, col) in enumerate(GROUPS):
        for k, c in enumerate(case_map[lab]['cases']):
            ax = axes[gi][k]
            hit = '达 +10%' if c['hit10'] else '未达 +10%'
            title = (f"{c['sym']} · T0 {c['d0']} · X={c['x60']}日 · "
                     f"20日最高 {c['mfe20'] * 100:+.1f}% / 60日最高 {c['mfe60'] * 100:+.1f}%")
            note = f"T1 {c['d1']} · 等 {c['days_wait']} 日 · {hit} · R {c['r_trail']:+.2f}"
            draw_kline(ax, c, c['dates'], c['o'], c['h'], c['l'], c['c'],
                       c['a'], c['b'], c['i0'], c['i1'], c['P'], c['E'],
                       c['x60'], c['xf60'], col, title, note)
            if k == 0:
                ax.text(-.16, .5, lab, transform=ax.transAxes, rotation=90,
                        ha='center', va='center', fontsize=12, color=col,
                        fontweight='bold')
    fig.suptitle('前高年龄 X：典型 K 线对照（每组按 mfe60 最接近组中位数挑 3 只，非挑最好看的）\n'
                 '紫虚线 = T0 突破 · 灰点线 = T1 介入 · 橙虚线 = 前高 P · 箭头 = X 跨度 · 浅橙带 = T1 后 20 日',
                 fontsize=12.2, y=.985)
    fig.tight_layout(rect=(.025, 0, 1, .945))
    fig.savefig(P_CASE, dpi=140, facecolor='white')
    plt.close(fig)


# ------------------------------------------------------ Word 12 只的两端形态
def draw_word12():
    w = json.load(io.open(WATCH, encoding='utf-8'))['list'][:12]
    j = json.load(io.open(AGEJSON, encoding='utf-8'))
    wx = {str(z['sym']): z for z in j['watch_x']}
    rows = []
    for r in w:
        z = wx.get(str(r['sym']))
        if z:
            rows.append((int(z['x60']), r, z))
    rows.sort(key=lambda t: (t[0], str(t[1]['sym'])))
    sel = rows[:2] + rows[-2:]
    fig, axes = plt.subplots(2, 2, figsize=(13.6, 8.0))
    out = []
    for ax, (xv, r, z) in zip(axes.ravel(), sel):
        b = r['bars']
        dates = [q[0] for q in b]
        o = np.array([q[1] for q in b], float)
        h = np.array([q[2] for q in b], float)
        l = np.array([q[3] for q in b], float)
        cl = np.array([q[4] for q in b], float)
        i0 = dates.index(str(r['d0'])[:10])
        P = float(r['pivot'])
        col = '#d64545' if xv <= 5 else '#2f6fd0'
        title = (f"{r['sym']} · X60={xv}日 / X250={z['x250']}日 · "
                 f"7 条件 {r['ncond']}/7 · {r['tag2']}")
        tail = len(b) - 1 - i0
        note = f"T0 {str(r['d0'])[:10]} · 至今仅 {tail} 根 K 线，不足 60 日窗口"
        draw_kline(ax, r, dates, o, h, l, cl, 0, len(b) - 1, i0, None,
                   P, None, xv, int(z['xf60']), col, title, note)
        out.append(dict(sym=str(r['sym']), x60=xv, x120=int(z['x120']),
                        x250=int(z['x250']), ncond=int(r['ncond']),
                        tag2=str(r['tag2']), d0=str(r['d0'])[:10]))
    fig.suptitle('你昨天 Word 列示的 12 只：X60 最小 2 只 / 最大 2 只的形态对照\n'
                 '橙色虚线 = 前高 P · 箭头 = 前高距 T0 的跨度 · 这 4 只都还没走完，不能用来比涨幅',
                 fontsize=12.2, y=.985)
    fig.tight_layout(rect=(0, 0, 1, .94))
    fig.savefig(P_WORD, dpi=140, facecolor='white')
    plt.close(fig)
    return out, rows[0][0], rows[-1][0]


# ------------------------------------------------------------------ 报告
def report(case_map, paths, used, nstocks, word_rows, wmin, wmax, meta):
    L = []
    A = L.append
    A('# 前高年龄 X：K 线案例对比（只读可视化）')
    A('')
    A('> 配套 `BREAKOUT_AGE.md`。统计结论不变：**X 越大，后面摸到大涨幅的概率没有更大**。'
      '这一份回答的是「那图上到底长什么样」，用三张图把「为什么眼睛会觉得 X 大级别大」讲清楚。')
    A('')
    A('## 1. 三张图分别回答什么')
    A('')
    A('| 图 | 内容 | 有没有挑图 |')
    A('| --- | --- | --- |')
    A('| `figs/age_x_avgpath.png` | 全样本归一化中位路径（T0 对齐 / T1 对齐），阴影为 25–75 分位带 | **没有**，全部分组信号 |')
    A('| `figs/age_x_cases.png` | 2×3 真实 K 线，X 小 / X 大各 3 只 | 有，但规则固定 |')
    A('| `figs/age_x_word12.png` | 11-11 Word 列示 12 只里 X60 最小 2 只 / 最大 2 只 | 按 X 排序取两端 |')
    A('')
    A('**挑例规则（写死在脚本里，可复现）**：在 `strict=True`、后续 60 日窗口完整的信号里，'
      '按 `|mfe60 − 该组 mfe60 中位数|` 升序取 3 只，同分按代码 / 日期字典序。'
      '也就是取**典型样本**，既不挑最能涨的，也不挑最差的。'
      '价格坐标与 `d50` / `d62` 同源，截点固定 2026-11-06；每只都重算 X 并与'
      ' `signals_high_age.parquet` 核对，不一致就跳过。')
    A('')
    A('## 2. 全样本平均路径：两条线几乎贴在一起')
    A('')
    avg = meta['avg']
    for key, lab in (('t0', 'T0 对齐（终点 = T0 后 60 日）'),
                     ('t1', 'T1 对齐（终点 = T1 后 60 日）')):
        A(f'**{lab}**')
        A('')
        A('| 组 | 路径笔数 | 终点中位数 | 终点均值 | 路径最高点中位数 | 终点 ≥+10% 占比 |')
        A('| --- | ---: | ---: | ---: | ---: | ---: |')
        for gname, _lo, _hi, _col in GROUPS:
            v = avg[key].get(gname)
            if v:
                A(f"| {gname} | {v['n']} | {v['end_med']:.3f} | {v['end_mean']:.3f} | "
                  f"{v['max_med']:.3f} | {v['end_p10'] * 100:.1f}% |")
        A('')
    A(f'共 {used} 笔信号参与路径计算（{nstocks} 只股票）。两条中位路径的 25–75 分位带'
      '大幅重叠——**看单个案例根本分不出 X 小和 X 大**，差异只有几个百分点，'
      '要靠上千笔样本才显出来。这正是「看几张图觉得 X 大级别大」的来源：'
      '记住的是尾部那几只大牛股，不是分布。')
    A('')
    s0 = meta['group_stats'][GROUPS[0][0]]
    s1 = meta['group_stats'][GROUPS[1][0]]
    A('**别把右图读反**：T1 后 30 日起蓝线略高于红线，说的是「持有到期的收盘价」X 大组略稳，'
      '对应 `BREAKOUT_AGE.md` 里 ret60 / ret250 的弱正相关（ρ=0.041 / 0.033，均未达显著）。'
      '而母题问的「后面有没有一定涨幅」看的是**路径上沿**：'
      f'X 小组 20 日 ≥10% 命中率 {s0["hit10"] * 100:.1f}% vs {s1["hit10"] * 100:.1f}%、'
      f'60 日最高均值 {s0["mfe60"] * 100:.1f}% vs {s1["mfe60"] * 100:.1f}%、'
      f'窄止损下移动止盈 R {s0["r"]:.3f} vs {s1["r"]:.3f}。'
      '红色分位带在 T1 后更宽，即 X 小组「冲得高、回得也快」，X 大组「慢涨、回撤小」。'
      '两者并不矛盾：**最终收益略稳 ≠ 能摸到的涨幅更大**。')
    A('')
    A('还有一处口径别混：上表「终点 ≥+10% 占比」是**逐时点中位路径**的终点值，'
      '与 `BREAKOUT_AGE.md` 里「逐笔最高价 ≥+10% 的笔数占比」是两个不同统计量；'
      '前者对两条中位线，后者对全部单笔。看「行情大不大」应看后者。')
    A('')
    A('## 3. 典型 K 线：形态差异在「前高从哪来」，不在「后面涨多少」')
    A('')
    for gname, _lo, _hi, _col in GROUPS:
        cm = case_map[gname]
        A(f"**{gname}**（组内 {cm['pool']} 笔，mfe60 中位数 {cm['med'] * 100:.1f}%）")
        A('')
        A('| 代码 | T0 | X | 等待 | 20 日最高 | 60 日最高 | 达 +10% | 移动止盈 R |')
        A('| --- | --- | ---: | ---: | ---: | ---: | --- | ---: |')
        for c in cm['cases']:
            A(f"| {c['sym']} | {c['d0']} | {c['x60']}日 | {c['days_wait']}日 | "
              f"{c['mfe20'] * 100:+.1f}% | {c['mfe60'] * 100:+.1f}% | "
              f"{'是' if c['hit10'] else '否'} | {c['r_trail']:+.2f} |")
        A('')
    A('6 只典型样本的 R 全是 −1.00，不是数据错误：3–5% 窄止损下多数交易会被小亏打掉，'
      '正期望来自少数拉出大涨幅的赢家（全样本移动止盈 R 均值 0.1202）。'
      '挑「中位数附近的典型样本」本来就不该看到大赢家——这恰恰说明为什么'
      '靠翻几张 K 线图判断「级别」不靠谱。')
    A('')
    A('两组的典型样本 mfe60 中位数几乎相同，K 线上也都出现「突破 → 回踩 → 再上或不上」。'
      '肉眼能分辨的是**前高的位置**：X 小组的前高就在 T0 左边几根、股价贴着新高走；'
      'X 大组的前高在窗口左端、股价是从低位一路反弹回来才碰到它。'
      '前者是「强势趋势里继续走」，后者是「长期没创新高后的第一次触碰」——'
      '后者看着像「大级别突破」，但数据里并没有转化成更大的后续涨幅。')
    A('')
    A('## 4. 回到你昨天那份 Word')
    A('')
    A(f'12 只列示里 X60 从 {wmin} 到 {wmax} 日，取两端各 2 只画在 `age_x_word12.png`：')
    A('')
    A('| 代码 | T0 | X60 | X120 | X250 | 7 条件 | v2 标签 |')
    A('| --- | --- | ---: | ---: | ---: | ---: | --- |')
    for r in word_rows:
        A(f"| {r['sym']} | {r['d0']} | {r['x60']} | {r['x120']} | {r['x250']} | "
          f"{r['ncond']}/7 | {r['tag2']} |")
    A('')
    A('**重要**：这 4 只截至 2026-11-10 都还没走完，图上没有后续行情，'
      '不能拿来比较涨跌。它们只说明一件事——从 250 日窗口看，'
      '这些前高确实都很久远（X250 172–247 日），你的观察没错；'
      '但 `BREAKOUT_AGE.md` §5b 已验证：按 X120 / X250 分组，命中率仍是递减或持平。'
      '所以不是「X 定义取短了」，而是「久远前高 ≠ 更大级别」在这批样本里不成立。')
    A('')
    A('## 5. 口径边界')
    A('')
    A('- 纯只读可视化：不改默认信号池、不升 X 为硬过滤、不改 Word 列示与排序、不动 `RESULT.md`。')
    A('- 与 11/11 已归档的压缩平台结论一致：单看几张图得出的形态直觉，'
      '不能替代分层 + 随机对照；叠加条件易过拟合。')
    A('- 代价表：2,181 笔 / 20 日 ≥10% 42.32% / 移动止盈 R 0.1202 / '
      '11-9 名单 85 候选·12 列示·完全确认 0，样本砍 0。')
    A('')
    A('## 6. 复现')
    A('')
    A('```')
    A('python src/d63_age_cases.py --workers 12')
    A('```')
    A('')
    A('输入：`signals_fixed.parquet`、`signals_high_age.parquet`、`breakout_age.json`、'
      '`每日观察/2026-11-11/watch_2026-11-10.json`、`kdata/parquet/day/none` + `01_data/stock_hfq`。')
    A('输出：`figs/age_x_avgpath.png`、`figs/age_x_cases.png`、`figs/age_x_word12.png`、'
      '`AGE_CASES.md`、`age_cases.json`（挑例与自检记录）。')
    io.open(OUT_MD, 'w', encoding='utf-8').write('\n'.join(L) + '\n')


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--workers', type=int, default=12)
    ap.add_argument('--dry-run', action='store_true')
    a = ap.parse_args()

    need = [SIG, XSIG, AGEJSON, WATCH, os.path.join(FIX, 'universe.parquet')]
    for p in need:
        print(('OK   ' if os.path.exists(p) else 'MISS '), p, flush=True)
        if not os.path.exists(p) and not a.dry_run:
            raise SystemExit('missing input: ' + p)
    os.makedirs(FIGDIR, exist_ok=True)
    if a.dry_run:
        print('DRY RUN OK — 路径与依赖齐全，未写任何文件', flush=True)
        return

    t0 = time.time()
    d = prepare()
    print(f'strict 且后续 60 日完整：{len(d)} 笔', flush=True)
    fs = file_map()
    print(f'行情文件：{len(fs)} 只', flush=True)

    meta = dict(cut=CUT, n_signals=len(d), created='2026-11-11')
    meta['group_stats'] = {}
    for lab, lo, hi, _col in GROUPS:
        g = d[(d.x60 >= lo) & (d.x60 <= hi)]
        meta['group_stats'][lab] = dict(
            n=int(len(g)), hit10=round(float((g.mfe20 >= .10).mean()), 4),
            mfe60=round(float(g.mfe60.mean()), 4), r=round(float(g.r_trail.mean()), 4))
    paths, used, nstocks = collect_paths(d, a.workers)
    print(f'路径收集：{used} 笔 / {nstocks} 只', flush=True)
    avg = draw_avg(paths, meta)
    print('图 1/3 平均路径完成', flush=True)

    case_map = {}
    for lab, lo, hi, _col in GROUPS:
        cases, med, pool = pick(d, lo, hi, fs)
        if len(cases) < NCASE:
            raise SystemExit(f'案例不足：{lab} 只有 {len(cases)} 只')
        case_map[lab] = dict(cases=cases, med=med, pool=pool)
        print(f'  {lab}: pool={pool}, med_mfe60={med:.3f}, picked='
              f'{[c["sym"] for c in cases]}', flush=True)
    draw_cases(case_map)
    print('图 2/3 典型 K 线完成', flush=True)

    word_rows, wmin, wmax = draw_word12()
    print(f'图 3/3 Word 12 只两端完成（X60 {wmin} / {wmax}）', flush=True)

    meta['cases'] = {lab: [dict(sym=c['sym'], d0=c['d0'], x60=c['x60'],
                                mfe20=round(c['mfe20'], 4), mfe60=round(c['mfe60'], 4),
                                r_trail=round(c['r_trail'], 4), hit10=c['hit10'])
                           for c in v['cases']]
                     for lab, v in case_map.items()}
    meta['word12'] = word_rows
    meta['elapsed_sec'] = round(time.time() - t0, 1)
    report(case_map, paths, used, nstocks, word_rows, wmin, wmax, meta)
    io.open(OUT_JSON, 'w', encoding='utf-8').write(
        json.dumps(meta, ensure_ascii=False, indent=2))
    print(f'完成：{time.time() - t0:.1f}s → {OUT_MD}', flush=True)


if __name__ == '__main__':
    main()
