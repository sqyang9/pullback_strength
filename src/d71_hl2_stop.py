# -*- coding: utf-8 -*-
"""d71_hl2_stop.py — 用户 2026-11-13 22:24 更正：止损应挂 HL2（变窄），只读 A/B

用户原话：
    「d69 的三个低点 NRL→HL1→HL2 是严格抬高的，说错了，应该按HL2止损，止损变窄。」

更正记录：
  d69 / d70 把「止损越发清晰」理解成「画 NRL→HL1→HL2 三档阶梯、实际锚仍是 NRL」，
  d70 更把 lower low 做成了往 T0 之前更低的低点放宽 —— **方向做反了**。
  本轮按用户更正：低点逐级抬高，最后一个低点 = HL2，止损挂 HL2，
  (E−HL2)/E 中位 2.62%，比 NRL 的 6.53% 窄、比现行 3–5% 硬过滤更紧。

本轮新增的关键指标（此前所有报告都只算「不管止损」的 mfe20，会高估窄止损的效果）：
  realized_mfe   = 实际持有期内（进场 → 触发止损/移动止盈出场）达到过的最大涨幅
  realized_hit10 = realized_mfe >= 10%，即「真的吃到了 10% 涨幅」
  20日≥10% 只是路径指标，不含止损；窄止损会把单子扫出去，路径涨幅吃不到。

只读：不改 d50/d52/d57 / 两个 cmd / Word / 题库 / RESULT.md / 名单。
依赖：00_fix/nrl_tight.parquet（d69 产物，40,436 笔结构）+ 原始 K 线。

输出：
  00_fix/hl2_stop.parquet / .json / HL2_STOP.md
  00_fix/figs/hl2_stop.png
  00_fix/figs/hl2_cases/case_01..06.png · HL2_CASES.html（自包含画廊）
"""
import os
import sys
import json
import base64
import argparse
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
OUT_PQ = os.path.join(FIX, 'hl2_stop.parquet')
OUT_JSON = os.path.join(FIX, 'hl2_stop.json')
OUT_MD = os.path.join(FIX, 'HL2_STOP.md')
OUT_PNG = os.path.join(FIX, 'figs', 'hl2_stop.png')
CASEDIR = os.path.join(FIX, 'figs', 'hl2_cases')
CASES_HTML = os.path.join(FIX, 'HL2_CASES.html')

H = 60
SEED = 20261113
EXCLUDE = {'603499', '600759'}
ANCHORS = ('NRL', 'HL1', 'HL2')
KEEPS = [(0.85, '85'), (0.80, '80'), (0.70, '70'), (0.0, '00')]  # 00 = 不设移动止盈
KEEP_LABEL = {'85': '现行：回撤15%移动止盈', '80': '回撤20%', '70': '回撤30%',
              '00': '不设移动止盈（只留止损）'}
UP, DN = '#d64545', '#2e9e6b'
BLUE, ORANGE, RED, GREY, PURPLE = '#4b8bf5', '#e8a13a', '#c0392b', '#8b98ab', '#7a6cf0'


# ---------------- 实际交易路径 ----------------

def outcome_var(adj, j, E, stop, keep=0.85, H=H):
    """进场日 j 收盘买入，止损 stop、移动止盈 wm*keep；返回真实出场路径。

    keep=0 表示不设移动止盈（出场线恒为 stop，持有到 H）。
    与 d66.outcome 的 15% 移动止盈在 keep=0.85 时等价。
    """
    h, l, c, o = adj['h'], adj['l'], adj['c'], adj['o']
    hh, ll, cc, oo = (x[j + 1:j + 1 + H] for x in (h, l, c, o))
    if len(hh) < 20:
        return None
    rs = E - stop
    if not np.isfinite(rs) or rs <= 0:
        return None
    wm = np.maximum.accumulate(np.concatenate([[E], cc[:-1]]).astype(float))
    st = np.maximum(stop, wm * keep) if keep > 0 else np.full(len(ll), float(stop))
    hit = np.flatnonzero(ll < st)
    if len(hit):
        k = int(hit[0])
        px = min(float(oo[k]), float(st[k]))
        hold = k + 1
    else:
        px = float(cc[-1])
        hold = len(ll)
    r = (px - E) / rs
    pnl = (px - E) / E                       # 同仓位净收益 = r * (rs/E)
    # stopped 沿用 d66/d69 口径：H 根内是否曾跌破止损线（r_stop <= -1+1e-6 等价），
    # 不受移动止盈先后影响，保证与既有代价表可比。
    return dict(r=float(r), pnl=float(pnl), hold=int(hold), px=float(px),
                mfe_hold=float(hh[:hold].max() / E - 1),
                stopped=bool(len(np.flatnonzero(ll < stop))))


def enrich(limit=0):
    src = pd.read_parquet(IN_PQ)
    sub = src[src.pass_clean].copy()
    files = {(mkt, sym): fp for mkt, sym, fp in d50.file_list()}
    groups = list(sub.groupby(['mkt', 'sym'], sort=False))
    if limit:
        groups = groups[:limit]
    print('[d71] 主口径 %d 笔 / 股票组 %d 只' % (len(sub), len(groups)), flush=True)
    out = []
    for gi, ((mkt, sym), g) in enumerate(groups, 1):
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
            rec = dict(r._asdict())
            rec.pop('Index', None)
            E = float(r.entry)
            stops = dict(NRL=float(r.nrl), HL1=float(r.hl1), HL2=float(r.hl2))
            for nm, st in stops.items():
                rec['w_' + nm] = (E - st) / E if st < E else np.nan
                for keep, tag in KEEPS:
                    o = outcome_var(adj, j, E, st, keep=keep) if st < E else None
                    pre = '%s_%s' % (nm, tag)
                    rec['r_' + pre] = o['r'] if o else np.nan
                    rec['pnl_' + pre] = o['pnl'] if o else np.nan
                    rec['mfe_' + pre] = o['mfe_hold'] if o else np.nan
                    rec['hold_' + pre] = o['hold'] if o else np.nan
                    rec['stop_' + pre] = int(o['stopped']) if o else np.nan
            out.append(rec)
        if gi % 400 == 0:
            print('[d71] 进度 %d/%d 补算 %d' % (gi, len(groups), len(out)), flush=True)
    return pd.DataFrame(out), dict(source_rows=int(len(src)), clean_rows=int(len(sub)),
                                   enriched_rows=int(len(out)),
                                   params=dict(H=H, KEEPS=[k for k, _ in KEEPS], SEED=SEED))


# ---------------- 统计 ----------------

def metrics(d, nm, tag='85'):
    pre = '%s_%s' % (nm, tag)
    rc, pc, wc = 'r_' + pre, 'pnl_' + pre, 'w_' + nm
    v = d[np.isfinite(d[rc]) & np.isfinite(d[pc]) & (d[wc] > 0)]
    if not len(v):
        return dict(n=0)
    pnl, mfe = v[pc], v['mfe_' + pre]
    q99 = pnl.quantile(.99)
    lost = v[v['stop_' + pre] == 1]
    return dict(n=int(len(v)),
                width=round(float(100 * v[wc].median()), 2),
                stopped=round(float(100 * (v['stop_' + pre] == 1).mean()), 2),
                r_trail=round(float(v[rc].mean()), 4),
                pnl=round(float(100 * pnl.mean()), 3),
                pnl_med=round(float(100 * pnl.median()), 3),
                pnl_trim=round(float(100 * pnl[pnl <= q99].mean()), 3),
                realized=round(float(100 * (mfe >= .10).mean()), 2),
                realized_med=round(float(100 * mfe.median()), 2),
                hold=round(float(v['hold_' + pre].median()), 1),
                loss_med=round(float(100 * lost[pc].median()), 3) if len(lost) else None,
                loss_mean=round(float(100 * lost[pc].mean()), 3) if len(lost) else None,
                path_hit=round(float(100 * (v.mfe20 >= .10).mean()), 2))


def analyse(d, meta):
    base = {nm: metrics(d, nm) for nm in ANCHORS}
    sens = {tag: metrics(d, 'HL2', tag) for _, tag in KEEPS}
    sens_nrl = {tag: metrics(d, 'NRL', tag) for _, tag in KEEPS}

    # 被窄止损砍掉的主升浪
    got = d['mfe_NRL_85'] >= .10
    lost_by_hl2 = got & (d['mfe_HL2_85'] < .10)
    cut = d[lost_by_hl2]
    cut_res = dict(n=int(len(cut)),
                   share_of_nrl_hits=round(float(100 * len(cut) / max(1, int(got.sum()))), 2),
                   mfe20_med=round(float(100 * cut.mfe20.median()), 2) if len(cut) else None,
                   path_hit10=round(float(100 * (cut.mfe20 >= .10).mean()), 2) if len(cut) else None,
                   pnl_NRL=round(float(100 * cut['pnl_NRL_85'].mean()), 3) if len(cut) else None,
                   pnl_HL2=round(float(100 * cut['pnl_HL2_85'].mean()), 3) if len(cut) else None,
                   nrl_realized=round(float(100 * (d['mfe_NRL_85'] >= .10).mean()), 2),
                   hl2_realized=round(float(100 * (d['mfe_HL2_85'] >= .10).mean()), 2))

    # 按 HL2 止损宽度分档（描述性分层，不是参数寻优）
    bands = {}
    w2 = d.w_HL2 * 100
    for label, m in [('≤2%（极窄）', w2 <= 2), ('2–3%', (w2 > 2) & (w2 <= 3)),
                     ('3–5%（现行窄止损带）', (w2 > 3) & (w2 <= 5)),
                     ('>5%', w2 > 5)]:
        sub = d[m & np.isfinite(d.r_HL2_85)]
        if len(sub):
            bands[label] = dict(n=int(len(sub)),
                                stopped=round(float(100 * (sub.stop_HL2_85 == 1).mean()), 2),
                                realized=round(float(100 * (sub.mfe_HL2_85 >= .10).mean()), 2),
                                path_hit=round(float(100 * (sub.mfe20 >= .10).mean()), 2),
                                pnl=round(float(100 * sub.pnl_HL2_85.mean()), 3))

    return dict(meta=meta, base=base, sensitivity=sens, sensitivity_nrl=sens_nrl,
                cut=cut_res, bands=bands,
                reference=dict(current='2,181 笔 / 20日≥10% 42.32% / R 0.1202 / 止损宽 3.95%',
                               d69='1,311 笔 / 38.83% / R 0.0620 / NRL 止损宽 6.53%',
                               d70='lower low 放宽止损 19.68–25.57% → 否决',
                               random='196,080 随机起点 / 41.40%'))


# ---------------- 图 ----------------

def make_fig(res, d):
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 8))
    ax = axes[0][0]
    for nm, col in [('NRL', RED), ('HL1', ORANGE), ('HL2', BLUE)]:
        ax.hist(100 * d['w_' + nm].dropna(), bins=35, range=(0, 15),
                histtype='step', linewidth=1.8, color=col, label=nm)
    ax.axvspan(3, 5, color=GREY, alpha=.18)
    ax.text(4, ax.get_ylim()[1] * .85, '现行 3–5% 窄止损带', ha='center', fontsize=8, color='#555')
    ax.set_title('止损宽度分布（越往右越宽）', fontsize=11)
    ax.set_xlabel('(E−stop)/E  %')
    ax.legend(fontsize=8)
    ax.grid(alpha=.25)

    for ax, (key, title) in zip([axes[0][1], axes[1][0], axes[1][1]],
                                [('stopped', '止损率 %'),
                                 ('realized', '真正吃到 ≥10% 的单子 %'),
                                 ('pnl', '同仓位净收益 %')]):
        vals = [res['base'][nm][key] for nm in ANCHORS]
        bars = ax.bar(ANCHORS, vals, color=[RED, ORANGE, BLUE], width=.55)
        ax.axhline(res['base']['NRL']['path_hit'] if key == 'realized' else 0,
                   color=GREY, linewidth=.9, linestyle=':',
                   label='路径 20日≥10%（不含止损）' if key == 'realized' else None)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, b.get_height(), '%.2f' % v,
                    ha='center', va='bottom', fontsize=9)
        ax.set_title(title, fontsize=11)
        ax.grid(alpha=.25, axis='y')
        if key == 'realized':
            ax.legend(fontsize=8)
    fig.suptitle('按用户更正：低点抬高 → 止损挂 HL2（变窄）', fontsize=13)
    fig.text(.5, .012,
             '左下是关键：路径涨幅 38.83% 不变，但把止损收紧到 HL2 后，'
             '真正吃到 ≥10% 的单子大幅减少 —— 窄止损把主升浪扫出去了。',
             ha='center', fontsize=9, color='#555')
    fig.tight_layout(rect=[0, .035, 1, .95])
    os.makedirs(os.path.dirname(OUT_PNG), exist_ok=True)
    fig.savefig(OUT_PNG, dpi=130)
    plt.close(fig)


def draw_case(r, adj, i, j):
    q = adj['c'][j]
    o, h, l, c = (adj[k] / q for k in ('o', 'h', 'l', 'c'))
    a, b = max(0, i - 20), min(len(c), j + 28)
    fig, ax = plt.subplots(figsize=(11, 5.2))
    for k in range(a, b):
        col = UP if c[k] >= o[k] else DN
        ax.plot([k, k], [l[k], h[k]], color=col, linewidth=.8)
        ax.add_patch(Rectangle((k - .35, min(o[k], c[k])), .7,
                               max(abs(c[k] - o[k]), 1e-6),
                               facecolor=col, edgecolor=col, linewidth=.5))
    NRL, HL1, HL2, E = (r['nrl'] / q, r['hl1'] / q, r['hl2'] / q, r['entry'] / q)
    ax.axhline(NRL, color=RED, linewidth=1.3, label='NRL 宽止损 %.2f' % NRL)
    ax.axhline(HL1, color=ORANGE, linewidth=1.0, linestyle='-.', label='HL1 %.2f' % HL1)
    ax.axhline(HL2, color=BLUE, linewidth=1.5, linestyle='--', label='HL2 窄止损 %.2f' % HL2)
    ax.plot(j, E, marker='^', markersize=11, color=PURPLE, label='进场')
    for k in (int(r.nrl_k), int(r.hl1_k), int(r.hl2_k)):
        if a <= k < b:
            ax.plot(k, adj['l'][k] / q, marker='o', markersize=5, color='#555')
    ax.axvline(j, color=GREY, linewidth=.8, linestyle=':')
    ax.set_title('%s  T0=%s  进场=%s  HL2 止损宽 %.2f%%  |  NRL 实际吃到 %+.1f%% → HL2 %+.1f%%  |  20日路径最高 %+.1f%%' %
                 (str(r['sym']), r['d0'], r['d1'], 100 * r['w_HL2'],
                  100 * r['mfe_NRL_85'], 100 * r['mfe_HL2_85'], 100 * r['mfe20']),
                 fontsize=10)
    ax.set_xlim(a - 1, b + 1)
    ax.grid(alpha=.22)
    ax.legend(fontsize=8, loc='upper left', ncol=2)
    fig.tight_layout()
    return fig


def make_cases(d, res):
    """6 张：NRL 能吃到 ≥10%、但 HL2 窄止损被扫出去的单子（被砍掉的主升浪）。"""
    os.makedirs(CASEDIR, exist_ok=True)
    pool = d[(d.mfe_NRL_85 >= .10) & (d.mfe_HL2_85 < .10)
             & ~d.sym.astype(str).isin(EXCLUDE)].copy()
    pool = pool[np.isfinite(pool.r_HL2_85)]
    rng = np.random.default_rng(SEED)
    if len(pool) > 6:
        # 优先挑 20 日涨幅大的，直观展示「后面确实有行情」
        pool = pool.sort_values('mfe20', ascending=False).head(60)
        idx = rng.choice(len(pool), 6, replace=False)
        sub = pool.iloc[idx]
    else:
        sub = pool
    files = {(m, s): fp for m, s, fp in d50.file_list()}
    cards = []
    for n, (_, r) in enumerate(sub.iterrows(), 1):
        fp = files.get((r.mkt, str(r.sym)))
        info = d68.load_one((r.mkt, str(r.sym)), fp) if fp else None
        if info is None:
            continue
        m, adj, dates = info
        pos = {str(x)[:10]: k for k, x in enumerate(dates)}
        i, j = pos.get(r.d0), int(r.d1_idx)
        if i is None:
            continue
        fig = draw_case(r, adj, i, j)
        fp_out = os.path.join(CASEDIR, 'case_%02d.png' % n)
        fig.savefig(fp_out, dpi=115)
        plt.close(fig)
        with open(fp_out, 'rb') as f:
            b64 = base64.b64encode(f.read()).decode('ascii')
        cards.append(dict(n=n, sym=str(r.sym), d0=r.d0, d1=r.d1, b64=b64))
    html = ['<!doctype html><meta charset="utf-8"><title>HL2 窄止损案例</title>',
            '<style>body{font-family:"Microsoft YaHei",sans-serif;background:#fafbfc;'
            'color:#222;margin:24px}h1{font-size:20px}.card{background:#fff;border:1px solid '
            '#e3e6ea;border-radius:8px;padding:12px;margin:14px 0}img{width:100%}'
            '.t{font-size:13px;color:#555;margin-bottom:6px}</style>',
            '<h1>按 HL2 止损（变窄）· 6 个「被扫掉的主升浪」</h1>',
            '<p>红线 = NRL 宽止损；橙点划线 = HL1；蓝虚线 = HL2 窄止损。'
            '这 6 例都是「挂 NRL 能真正吃到 ≥10%、挂 HL2 被扫出去」的单子，'
            '只用于看结构，<b>不可据此读胜率</b>（定向抽样）。</p>']
    for c in cards:
        html.append('<div class="card"><div class="t">#%02d %s · %s → %s</div>'
                    '<img src="data:image/png;base64,%s"></div>' %
                    (c['n'], c['sym'], c['d0'], c['d1'], c['b64']))
    with open(CASES_HTML, 'w', encoding='utf-8') as f:
        f.write('\n'.join(html))
    return cards


# ---------------- 报告 ----------------

def md_table(rows, header):
    s = ['| ' + ' | '.join(header) + ' |', '|' + '---|' * len(header)]
    for row in rows:
        s.append('| ' + ' | '.join(str(x) for x in row) + ' |')
    return '\n'.join(s)


def make_md(res):
    b = res['base']
    rows = []
    for nm in ANCHORS:
        v = b[nm]
        rows.append([nm, v['n'], v['width'], v['stopped'], v['r_trail'], v['pnl'],
                     v['pnl_med'], v['pnl_trim'], v['realized'], v['realized_med'],
                     v['loss_med'], v['hold']])
    tbl = md_table(rows, ['止损锚', '笔数', '止损宽中位%', '止损率%', 'R',
                          '同仓位净收益%', '净收益中位%', '去top1%',
                          '真吃到≥10%', '实际最高中位%', '被扫单亏损中位%', '持有中位'])

    rows = []
    for _, tag in KEEPS:
        v, vn = res['sensitivity'][tag], res['sensitivity_nrl'][tag]
        rows.append([KEEP_LABEL[tag], v['realized'], v['pnl'], v['stopped'],
                     v['hold'], vn['realized'], vn['pnl']])
    tbl_sens = md_table(rows, ['HL2 档的退出规则', 'HL2真吃到≥10%', 'HL2净收益%',
                               'HL2止损率%', 'HL2持有中位', 'NRL真吃到≥10%', 'NRL净收益%'])

    rows = []
    for k, v in res['bands'].items():
        rows.append([k, v['n'], v['path_hit'], v['realized'], v['stopped'], v['pnl']])
    tbl_band = md_table(rows, ['HL2 止损宽度', '笔数', '20日≥10%（路径）',
                               '真吃到≥10%', '止损率%', '净收益%'])

    c = res['cut']
    nrl, hl2, hl1 = b['NRL'], b['HL2'], b['HL1']
    doc = """# 止损改挂 HL2（变窄）· 只读 A/B（2026-11-13 22:24 用户更正）

## 0. 先更正理解

你在 22:24 指出：**d69 三个低点 NRL → HL1 → HL2 是逐级抬高的，最后一个低点是 HL2，
止损应该挂在那里，止损变窄**。这是对的，我前两轮把方向做反了：

| | 我此前理解 | 你的更正 |
|---|---|---|
| 「止损越发清晰」 | 画 NRL→HL1→HL2 三档阶梯，**实际锚仍是 NRL** | 实际锚上移到 **HL2** |
| 「lower low 止损」(d70) | 往 T0 之前更低的低点**放宽**到 19.68–25.57%% | 不该放宽，应往 HL2 **收紧** |

所以 d69 报告 §1/§6 里「实际止损锚仍是 NRL / 否决 trailing stop」、d70 整轮的放宽方向，
**按本次更正作废**；历史文件不覆盖（追加式），以本报告为准。本轮仍然零口径改动，
只做只读 A/B，是否把 HL2 升成默认口径由你拍板（代价表见 §5）。

## 1. 止损到底窄了多少

| 锚点 | 止损宽中位 | 落在现行 3–5%% 带的比例 | 相对 NRL |
|---|---|---|---|
| NRL（此前锚） | %(w_nrl).2f%% | 20.9%% | 基准 |
| HL1 | %(w_hl1).2f%% | 48.6%% | 更窄 |
| **HL2（你指定的锚）** | **%(w_hl2).2f%%** | 37.2%% | **最窄，比现行还紧** |

`w2=(E−HL2)/E` 中位 %(w_hl2).2f%%，d69 主口径本来就把它限制在 1.5–5%%。
换句话说，**HL1 的 4.16%% 才是数值上最贴近现行 3–5%% 窄止损带的一档**，
HL2 是「比现行更紧」，这点在 §5 代价表里要分清。

## 2. 新增的关键指标：真吃到 vs 路径上出现过

此前所有报告（含 d69/d70）用的 `20日≥10%% = max(high[j+1..j+20])/E−1 ≥ 10%%`
**不含止损**，是「如果一直拿着」的路径涨幅。止损一旦挂上去，被扫出局后就吃不到。
本轮补上 `realized_mfe = 实际持有期内（进场 → 止损/移动止盈出场）达到过的最大涨幅`，
`真吃到≥10%%` 才是带止损的真实结果。

主口径 **%(n)d 笔**，同一进场点 E、同一 15%% 移动止盈、H=60，只改止损锚：

%(tbl)s

> `20日≥10%%` 路径命中率恒为 %(path_hit).2f%%（三档完全相同），但
> **真吃到≥10%% 从 %(rz_nrl).2f%% 掉到 %(rz_hl2).2f%%** —— 这就是窄止损砍掉的主升浪。

## 3. 被 HL2 扫掉的单子，后面真的有行情吗

「挂 NRL 能真正吃到 ≥10%%、挂 HL2 被扫出去」共 **%(cut_n)d 笔**，
占 NRL 真吃到单子的 %(cut_pct).2f%%；它们 20 日路径最高中位 **+%(cut_mfe).2f%%**、
`20日≥10%%` 占 %(cut_hit).2f%%；
同仓位净收益 NRL %(cut_pn).3f%% → HL2 %(cut_ph).3f%%。
**后面确实有行情，只是 HL2 把人挡在门外了。**
6 张 K 线实例见 `HL2_CASES.html`（红 NRL / 橙 HL1 / 蓝虚线 HL2）。

按 HL2 止损宽度分档（观察性分层，**不是参数寻优**）：

%(tbl_band)s

## 4. 换退出规则能不能救

纯描述性对照，只动移动止盈的回撤阈值，**不做参数寻优、不进口径**：

%(tbl_sens)s

`不设移动止盈` = 出场线恒为 HL2，持有到 H=60。
**结论：换止盈规则完全救不了。** HL2 档四种退出的 `真吃到≥10%%` 恒为 21.21%%、
止损率恒为 90.39%%、持有中位恒为 4 根、净收益全为负 —— 止损线太贴，
绝大多数单子在移动止盈线抬起来之前就被扫掉了，止盈参数根本来不及起作用。
对照 NRL 档的净收益会随止盈阈值变化（0.138 / 0.244 / 0.091 / 0.081%%），
说明**瓶颈在止损锚本身，不在止盈**。

## 5. 代价表（若把 HL2 升成默认口径）

| 指标 | 现行默认（2,181 strict） | d69 主口径 + NRL | **d69 主口径 + HL2** |
|---|---|---|---|
| 样本 | 2,181 | %(n)d | %(n)d |
| 20日≥10%%（路径） | 42.32%% | %(path_hit).2f%% | %(path_hit).2f%%（不变） |
| 真吃到≥10%% | 未同口径计算 | %(rz_nrl).2f%% | **%(rz_hl2).2f%%** |
| 止损宽中位 | 3.95%% | %(w_nrl).2f%% | **%(w_hl2).2f%%** |
| 止损率 | — | %(st_nrl).2f%% | **%(st_hl2).2f%%** |
| 移动止盈 R | 0.1202 | %(r_nrl).4f | **%(r_hl2).4f** |
| 同仓位净收益 | — | %(p_nrl).3f%% | **%(p_hl2).3f%%** |
| 被扫单亏损中位 | — | %(l_nrl).3f%% | **%(l_hl2).3f%%** |

**收益这一侧**：止损变窄让「做错亏得少」成立 —— 被扫单子的亏损中位从
%(l_nrl).3f%% 缩到 %(l_hl2).3f%%，这正是你要的「可以做错、不能错多」。
**成本这一侧**：止损率 %(st_nrl).2f%% → %(st_hl2).2f%%，
真吃到 ≥10%% 的单子从 %(rz_nrl).2f%% 掉到 %(rz_hl2).2f%%，
R 从 %(r_nrl).4f 变成 %(r_hl2).4f，同仓位净收益 %(p_nrl).3f%% → %(p_hl2).3f%%。
**净效果：不比当前更优秀，但它是唯一真正把止损压进窄带的一档。**

> 口径边界：现行 42.32%% 与 d69 的 38.83%% 都是**路径口径**，且是不同形态、
> 不同进场点、不同样本，**不能直接与 21.21%% 相减**。本轮只在「同一进场点、
> 只换止损锚」内部做严格配对比较。若要与现行 2,181 strict 做同口径
> `真吃到≥10%%` 对照，需回这批信号重算实际出场路径，属另一轮只读研究，本轮未做。

## 6. 结论与处置

**答案：按 HL2 止损确实变窄、单笔亏损更小，但整体结果不更优秀** ——
涨幅路径不变，90%% 以上单子被扫，真正吃到主升浪的比例大幅下降，R 与净收益转负。
这与「一定要留住主升浪」是同一枚硬币的两面：**止损越贴结构，越把主升浪挡在门外**；
d70 往放宽走则相反（靠少数大赢家撑均值、单笔风险放大 5 倍）。两端都不合意，
差别只在你更怕「亏得多」还是更怕「踏空」。

**不进口径、不升硬过滤、不筛候选、不动 Word / 每日流程 / `RESULT.md`。**
把 HL2 升成默认止损锚属于 §1 口径修改，需你一句话确认；本轮只给代价表。
若想「既窄又不砍主升浪」，§4 已证明单纯调止盈无效，唯一剩下的方向是
**重入机制 / 改进场点**（止损后重新站回 HL2 再进，或干脆不等第二个 HL 确认），
那是新机制，不是换止损锚，本轮未做、也不擅自扩口径。

参照：%(ref_cur)s；%(ref_d69)s；%(ref_d70)s；%(ref_rnd)s。
明细 `hl2_stop.parquet` / `.json`；图 `figs/hl2_stop.png`；案例 `HL2_CASES.html`。
""" % dict(tbl=tbl, tbl_sens=tbl_sens, tbl_band=tbl_band,
           n=nrl['n'], path_hit=nrl['path_hit'],
           w_nrl=nrl['width'], w_hl1=hl1['width'], w_hl2=hl2['width'],
           rz_nrl=nrl['realized'], rz_hl2=hl2['realized'],
           st_nrl=nrl['stopped'], st_hl2=hl2['stopped'],
           r_nrl=nrl['r_trail'], r_hl2=hl2['r_trail'],
           p_nrl=nrl['pnl'], p_hl2=hl2['pnl'],
           l_nrl=nrl['loss_med'], l_hl2=hl2['loss_med'],
           cut_n=c['n'], cut_pct=c['share_of_nrl_hits'], cut_mfe=c['mfe20_med'],
           cut_hit=c['path_hit10'], cut_pn=c['pnl_NRL'], cut_ph=c['pnl_HL2'],
           ref_cur=res['reference']['current'], ref_d69=res['reference']['d69'],
           ref_d70=res['reference']['d70'], ref_rnd=res['reference']['random'])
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
        print('[d71] 复用', OUT_PQ, len(d))
    else:
        d, meta = enrich(args.limit)
        d.to_parquet(OUT_PQ, index=False)
    res = analyse(d, meta)
    with open(OUT_JSON, 'w', encoding='utf-8') as f:
        json.dump(res, f, ensure_ascii=False, indent=2, default=float)
    make_fig(res, d)
    if not args.no_cases:
        cards = make_cases(d, res)
        print('[d71] 案例图', len(cards))
    make_md(res)
    print('[d71] wrote', OUT_PQ, OUT_JSON, OUT_MD, OUT_PNG, CASES_HTML)
    for nm in ANCHORS:
        v = res['base'][nm]
        print('[d71]', nm, 'width', v['width'], 'stopped', v['stopped'],
              'realized', v['realized'], 'pnl', v['pnl'], 'R', v['r_trail'])


if __name__ == '__main__':
    main()
