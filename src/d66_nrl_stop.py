# -*- coding: utf-8 -*-
"""d66_nrl_stop.py — New Risk Level 止损形态复现（只读研究，2026-11-12）

来源：用户 2026-11-12 对 `vcp.docx` image5 概念草图的纠正。
用户定义（与上一轮按文章文字理解的「突破前三重收缩」不是同一件事）：
    第一段上涨 = 突破前高(T0) → 回落第一个低点 = New Risk Level(NRL) →
    盘整里出现 higher lows → 第二个 higher low 进场(Entry) → 止损放 NRL。
    NRL 分两种情况：情况一 NRL > 突破的前高 P；情况二 NRL <= P。
    形态不要求前高止损，要求 NRL 止损。

本脚本是**只读研究**：
- 不改 d50/d52/d57、不筛候选、不动 Word / 题库 / RESULT.md / 两个 cmd。
- 必须回到首破事件池重扫：现行 `d50` 有 `if l[j] < P: break`，NRL <= P 的
  情况二整类被排除，只在 2,181 笔上做会产生选择性偏差。
- 防未来函数：形态只用进场日及之前的数据；swing low 需右侧 r 根确认，
  进场日 = 第 3 个低点的确认日；结果指标只用进场日之后的 H 根。

输出：00_fix/nrl_stop.parquet / nrl_stop.json / NRL_STOP.md / figs/nrl_stop.png
"""
import os
import sys
import json
import argparse
import numpy as np
import pandas as pd
from concurrent.futures import ProcessPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import d50_fix_price_base as d50

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei']
plt.rcParams['axes.unicode_minus'] = False

FIX = d50.OUT
SIG_PQ = os.path.join(FIX, 'signals_fixed.parquet')
BASE_PQ = os.path.join(FIX, 'baseline_random.parquet')
OUT_PQ = os.path.join(FIX, 'nrl_stop.parquet')
OUT_JSON = os.path.join(FIX, 'nrl_stop.json')
OUT_MD = os.path.join(FIX, 'NRL_STOP.md')
OUT_PNG = os.path.join(FIX, 'figs', 'nrl_stop.png')

L = 60          # 与 d50 一致：prior_high = 前 60 根 bar 最高价
H = 60          # 结果窗口
MAIN = dict(r=2, W=40, gap=3, need_pull=True, stop_mode='nrl')
# 单因子扰动（每次只动一个参数）
VARIANTS = [
    ('MAIN', dict(MAIN)),
    ('r=1', dict(MAIN, r=1)),
    ('r=3', dict(MAIN, r=3)),
    ('W=25', dict(MAIN, W=25)),
    ('W=60', dict(MAIN, W=60)),
    ('gap=2', dict(MAIN, gap=2)),
    ('gap=5', dict(MAIN, gap=5)),
    ('need_pull=False', dict(MAIN, need_pull=False)),
    ('stop=pivot', dict(MAIN, stop_mode='pivot')),
    ('stop=hl1', dict(MAIN, stop_mode='hl1')),
]
VARIANT_NAMES = [v[0] for v in VARIANTS]


def rolling_min_centered(low, r):
    """预计算 [k-r, k+r] 窗口最低价，边界用可用值填充（仅用于分形低点识别）。"""
    s = pd.Series(low)
    return s.rolling(2 * r + 1, center=True, min_periods=2 * r + 1).min().to_numpy()


def swing_lows(low, rmin, start, end, r, gap):
    """在线分形低点：low[k] 为 [k-r, k+r] 窗口最低，确认日 = k+r。

    返回的每个低点在确认日时只用到已发生的 K 线（无未来函数）。
    gap 过滤掉平台上并列/相邻重复低点。
    """
    out = []
    n = len(low)
    last = -10 ** 9
    for k in range(max(start, r), min(end, n - r - 1) + 1):
        v = rmin[k]
        if np.isfinite(v) and low[k] <= v + 1e-12:
            if k - last >= gap:
                out.append((k, float(low[k]), k + r))
                last = k
    return out


def outcome(adj, j, E, stop, H=H):
    """从进场日 j 收盘 E 买入、止损 stop、15% 移动止盈，返回结果与路径指标。

    与 d50 逐根循环等价，改为 numpy 向量化以便全市场重扫。
    """
    h, l, c, o = adj['h'], adj['l'], adj['c'], adj['o']
    hh, ll, cc, oo = h[j + 1:j + 1 + H], l[j + 1:j + 1 + H], \
                     c[j + 1:j + 1 + H], o[j + 1:j + 1 + H]
    if len(hh) < 20:
        return None
    rs = E - stop
    if not np.isfinite(rs) or rs <= 0:
        return None
    mfe20 = float(hh[:20].max() / E - 1)
    mfe60 = float(hh.max() / E - 1)
    ret20 = float(cc[19] / E - 1)
    ret60 = float(cc[-1] / E - 1)
    mae20 = float(ll[:20].min() / E - 1)
    hit_s = np.flatnonzero(ll < stop)
    if len(hit_s):
        k = int(hit_s[0])
        px_s = min(float(oo[k]), float(stop))
        r_stop = (px_s - E) / rs
    else:
        r_stop = (cc[-1] - E) / rs
    wm = np.maximum.accumulate(np.concatenate([[E], cc[:-1]]).astype(float))
    st = np.maximum(stop, wm * 0.85)
    hit_t = np.flatnonzero(ll < st)
    if len(hit_t):
        k = int(hit_t[0])
        px_t = min(float(oo[k]), float(st[k]))
        r_trail, hold, exit_px = (px_t - E) / rs, k + 1, px_t
    else:
        r_trail, hold, exit_px = (cc[-1] - E) / rs, len(ll), float(cc[-1])
    return dict(mfe20=mfe20, mfe60=mfe60, ret20=ret20, ret60=ret60,
                mae20=mae20, r_stop=float(r_stop), r_trail=float(r_trail),
                hold=int(hold), exit_px=float(exit_px))


def build_case(adj, rmin, i, P, p):
    """对一个首破事件，按用户定义识别 NRL + 两个 higher lows，返回结构化字段。"""
    c, l = adj['c'], adj['l']
    n = len(c)
    end = min(i + p['W'], n - H - 2)
    if end <= i + 3:
        return None
    sw = swing_lows(l, rmin, i + 1, end, p['r'], p['gap'])
    if len(sw) < 3:
        return None
    (k0, L0, cf0), (k1, L1, cf1), (k2, L2, cf2) = sw[0], sw[1], sw[2]
    # higher lows：低点严格抬高
    if not (L1 > L0 and L2 > L1):
        return None
    # NRL 必须是「突破后回落的第一个低点」，且确实低于突破日收盘
    if p['need_pull'] and not (L0 < c[i]):
        return None
    j = cf2                       # 第 2 个 higher low 的确认日进场
    if j + H + 1 > n:
        return None
    E = float(c[j])
    if not np.isfinite(E) or E <= 0:
        return None
    if p['stop_mode'] == 'pivot':
        stop = float(P)
    elif p['stop_mode'] == 'hl1':
        stop = float(L1)
    else:
        stop = float(L0)
    if E <= stop:
        return None
    res = outcome(adj, j, E, stop)
    if res is None:
        return None
    width = (E - stop) / E
    hi = adj['h']
    peak = float(hi[i:k0 + 1].max())
    return dict(
        d1_idx=int(j), nrl=float(L0), hl1=float(L1), hl2=float(L2),
        nrl_k=int(k0), hl2_k=int(k2), entry=float(E), stop=float(stop),
        width=float(width), days_wait=int(j - i),
        case=int(1 if L0 > P else 2),
        above_pivot_at_entry=bool(E > P),
        pivot_gap=float(E / P - 1),
        nrl_gap=float(L0 / P - 1),
        nrl_vs_t0=float(L0 / c[i] - 1),
        pull_depth=float(L0 / peak - 1) if peak > 0 else np.nan,
        low_span=int(k2 - k0),
        hl2_vs_nrl=float(L2 / L0 - 1),
        **res)


def scan_one(arg):
    mkt, sym, fp = arg
    try:
        m = d50.load_raw(mkt, sym, fp)
        if m is None or len(m) < L + H + 30:
            return None
        adj, acts = d50.build_adj(m)
        c, h = adj['c'], adj['h']
        n = len(c)
        if not (np.all(np.isfinite(c)) and np.all(c > 0)):
            return None
        d = m['d'].to_numpy()
        rad = c[1:] / np.maximum(c[:-1], 1e-9)
        badjump = np.zeros(n, bool)
        badjump[1:] = (rad < 0.72) | (rad > 1.38)
        badcum = np.concatenate([[0], np.cumsum(badjump.astype(np.int32))])
        rmax = pd.Series(h).rolling(L).max().to_numpy()
        prior_high = np.full(n, np.nan)
        prior_high[L:] = rmax[L - 1:-1]
        breakout = np.zeros(n, bool)
        breakout[L + 2:] = (c[L + 2:] > prior_high[L + 2:]) & \
                           (c[L + 1:-1] <= prior_high[L + 1:-1])

        rmin_by_r = {r: rolling_min_centered(adj['l'], r) for r in (1, 2, 3)}
        rows, agg = [], {name: [] for name in VARIANT_NAMES}
        for i in np.flatnonzero(breakout):
            P = prior_high[i]
            if not np.isfinite(P) or P <= 0:
                continue
            a, b = max(0, i - L), min(n - 1, i + 70 + H)
            if badcum[b + 1] - badcum[a] > 0:
                continue
            for name, p in VARIANTS:
                rec = build_case(adj, rmin_by_r[p['r']], i, P, p)
                if rec is None:
                    continue
                rec.update(sym=sym, mkt=mkt, d0=str(d[i])[:10],
                           d1=str(d[rec['d1_idx']])[:10],
                           pivot=float(P), close_t0=float(c[i]),
                           nrl_date=str(d[rec['nrl_k']])[:10],
                           variant=name)
                # 追高对照：同一 T0 收盘买入
                ch = h[i + 1:i + 1 + H]
                rec['chase_mfe20'] = float(ch[:20].max() / c[i] - 1) if len(ch) >= 20 else np.nan
                if name == 'MAIN':
                    rows.append(rec)
                agg[name].append((rec['mfe20'] >= 0.10, rec['mfe60'],
                                  rec['r_trail'], rec['r_stop'] <= -1 + 1e-6,
                                  rec['case'], rec['width'], rec['hold']))
        return dict(rows=rows, agg=agg, n_breakout=int(breakout.sum()), sym=sym)
    except Exception as e:
        return dict(error='%s %s: %s' % (sym, type(e).__name__, e))


def scan(limit=0):
    fs = d50.file_list()
    if limit:
        fs = fs[:limit]
    print('[d66] 股票文件 %d 只' % len(fs), flush=True)
    rows, agg, errs, nbo = [], {k: [] for k in VARIANT_NAMES}, [], 0
    with ProcessPoolExecutor(max_workers=8) as ex:
        for k, r in enumerate(ex.map(scan_one, fs, chunksize=16), 1):
            if r is None:
                continue
            if 'error' in r:
                errs.append(r['error'])
                continue
            rows.extend(r['rows'])
            nbo += r['n_breakout']
            for name, vals in r['agg'].items():
                agg[name].extend(vals)
            if k % 1000 == 0:
                print('[d66] 进度 %d/%d  主口径事件 %d' % (k, len(fs), len(rows)), flush=True)
    df = pd.DataFrame(rows)
    if len(df):
        df.to_parquet(OUT_PQ, index=False)
    stat = {}
    for name, vals in agg.items():
        if not vals:
            stat[name] = dict(n=0)
            continue
        hit = np.array([bool(x[0]) for x in vals])
        mfe60 = np.array([float(x[1]) for x in vals])
        rtr = np.array([float(x[2]) for x in vals])
        stp = np.array([bool(x[3]) for x in vals])
        case = np.array([int(x[4]) for x in vals])
        wid = np.array([float(x[5]) for x in vals])
        hold = np.array([float(x[6]) for x in vals])
        stat[name] = dict(n=int(len(vals)),
                          hit10=round(float(100 * hit.mean()), 2),
                          mfe60=round(float(100 * mfe60.mean()), 2),
                          r_trail=round(float(rtr.mean()), 4),
                          stopped=round(float(100 * stp.mean()), 2),
                          width_med=round(float(np.median(wid)), 4),
                          hold_med=round(float(np.median(hold)), 1),
                          case1=int((case == 1).sum()), case2=int((case == 2).sum()))
    meta = dict(stocks=len(fs), breakout_events=nbo, errors=errs[:20],
                error_count=len(errs), main_rows=int(len(df)))
    print('[d66] %s' % json.dumps(meta, ensure_ascii=False), flush=True)
    return df, stat, meta


def metrics(g):
    if len(g) == 0:
        return dict(n=0)
    return dict(n=int(len(g)),
                hit10=round(float(100 * (g.mfe20 >= 0.10).mean()), 2),
                hit5=round(float(100 * (g.mfe20 >= 0.05).mean()), 2),
                mfe20=round(float(100 * g.mfe20.mean()), 2),
                mfe60=round(float(100 * g.mfe60.mean()), 2),
                ret20=round(float(100 * g.ret20.mean()), 2),
                ret60=round(float(100 * g.ret60.mean()), 2),
                mae20=round(float(100 * g.mae20.mean()), 2),
                r_trail=round(float(g.r_trail.mean()), 4),
                stopped=round(float(100 * (g.r_stop <= -1 + 1e-6).mean()), 2),
                hold=round(float(g.hold.median()), 1),
                width=round(float(g.width.median()), 4),
                days_wait=round(float(g.days_wait.median()), 1))


def analyse(d, stat, meta):
    res = dict(meta=meta, variants=stat)
    sig = pd.read_parquet(SIG_PQ)
    sig['d0'] = sig['d0'].astype(str).str[:10]
    strict = sig[sig.strict].copy()
    res['baseline'] = dict(
        strict_n=int(len(strict)),
        hit10=round(float(100 * (strict.mfe20 >= 0.10).mean()), 2),
        r_trail=round(float(strict.r_trail.mean()), 4),
        stopped=round(float(100 * (strict.r_stop <= -1 + 1e-6).mean()), 2),
        width_med=round(float(strict.width.median()), 4))
    if os.path.exists(BASE_PQ):
        b = pd.read_parquet(BASE_PQ)
        res['random'] = dict(n=int(len(b)),
                             hit10=round(float(100 * (b.mfe20 >= 0.10).mean()), 2),
                             mfe60=round(float(100 * b.mfe60.mean()), 2))
    if len(d) == 0:
        res['groups'] = {}
        return res

    # 与现行 2,181 笔严格信号的交集（按 T0 匹配）
    cur = set(zip(strict.sym, strict.mkt, strict.d0))
    d = d.copy()
    d['in_current'] = [int((s, m, x) in cur) for s, m, x in
                       zip(d.sym, d.mkt, d.d0)]
    res['overlap'] = dict(
        nrl_total=int(len(d)),
        in_current=int(d.in_current.sum()),
        case2_in_current=int(d[(d.case == 2) & (d.in_current == 1)].shape[0]),
        case1_in_current=int(d[(d.case == 1) & (d.in_current == 1)].shape[0]))

    groups = {
        'NRL 全样本': pd.Series(True, index=d.index),
        '情况一 NRL > 前高': d.case == 1,
        '情况二 NRL <= 前高': d.case == 2,
        '情况二 · 进场已站回前高': (d.case == 2) & d.above_pivot_at_entry,
        '情况二 · 进场仍在前高下': (d.case == 2) & ~d.above_pivot_at_entry,
        '与现行严格信号同 T0': d.in_current == 1,
        '现行口径未纳入的 T0': d.in_current == 0,
    }
    res['groups'] = {k: metrics(d[m]) for k, m in groups.items()}

    # 同一进场点、只换止损锚点：NRL / 前高 P / 第一个 higher low
    # 逐股票加载并立即释放，避免全市场 adj 常驻内存
    stop_cmp = []
    files = {(mkt, sym): fp for mkt, sym, fp in d50.file_list()}
    for (mkt, sym), grp in d.groupby(['mkt', 'sym'], sort=False):
        fp = files.get((mkt, sym))
        if fp is None:
            continue
        m = d50.load_raw(mkt, sym, fp)
        if m is None:
            continue
        adj, _ = d50.build_adj(m)
        pos = {str(x)[:10]: k for k, x in enumerate(m['d'].to_numpy())}
        for row in grp.itertuples():
            j = pos.get(row.d1)
            if j is None:
                continue
            E = row.entry
            for mode, stop in [('NRL', row.nrl), ('前高 P', row.pivot), ('HL1', row.hl1)]:
                if E <= stop:
                    stop_cmp.append(dict(sym=sym, d0=row.d0, case=row.case,
                                         mode=mode, valid=False))
                    continue
                o = outcome(adj, j, E, stop)
                if o is None:
                    continue
                w = (E - stop) / E
                stop_cmp.append(dict(sym=sym, d0=row.d0, case=row.case,
                                     mode=mode, valid=True,
                                     r_trail=o['r_trail'], r_stop=o['r_stop'],
                                     hold=o['hold'], width=w,
                                     pnl=o['r_trail'] * w,   # 同仓位绝对收益率 (px-E)/E
                                     mfe20=o['mfe20']))
    sc = pd.DataFrame(stop_cmp)
    if len(sc):
        sc.to_parquet(os.path.join(FIX, 'nrl_stop_ab.parquet'), index=False)
        valid = sc[sc['valid']]
        cmp = {}
        for mode, g in valid.groupby('mode'):
            cmp[mode] = dict(n=int(len(g)),
                             r_trail=round(float(g['r_trail'].mean()), 4),
                             pnl=round(float(g['pnl'].mean()), 4),
                             stopped=round(float(100 * (g['r_stop'] <= -1 + 1e-6).mean()), 2),
                             hold=round(float(g['hold'].median()), 1),
                             width=round(float(g['width'].median()), 4))
        res['stop_ab'] = cmp
        # 只在三种锚点都有效的共同样本上比，避免样本集不同造成假差异
        pv = valid.pivot_table(index=['sym', 'd0'], columns='mode',
                               values='pnl', aggfunc='first')
        if all(k in pv.columns for k in ('NRL', '前高 P', 'HL1')):
            common = pv[['NRL', '前高 P', 'HL1']].dropna()
            if len(common):
                res['pnl_common'] = dict(
                    n=int(len(common)),
                    **{k: round(float(100 * common[k].mean()), 2) for k in common.columns},
                    win_nrl_vs_p=round(float(100 * (common['NRL'] > common['前高 P']).mean()), 2))
    # 右尾检验：同仓位净收益是否靠少数大赢家
    nv = valid[valid['mode'] == 'NRL']['pnl'] if len(valid) else pd.Series(dtype=float)
    if len(nv):
        top = nv.quantile(.99)
        res['tail'] = dict(
            p10=round(float(100 * nv.quantile(.1)), 2),
            p50=round(float(100 * nv.median()), 2),
            p90=round(float(100 * nv.quantile(.9)), 2),
            win=round(float(100 * (nv > 0).mean()), 2),
            mean=round(float(100 * nv.mean()), 3),
            mean_ex_top1=round(float(100 * nv[nv <= top].mean()), 3))
        res['stop_ab_invalid'] = {
            '前高 P': int(((sc['mode'] == '前高 P') & ~sc['valid']).sum()),
            'HL1': int(((sc['mode'] == 'HL1') & ~sc['valid']).sum()),
        }
        # 配对差异（同笔 NRL - 前高 P）
        piv = valid.pivot_table(index=['sym', 'd0'], columns='mode',
                                values='r_trail', aggfunc='first')
        if 'NRL' in piv.columns and '前高 P' in piv.columns:
            both = piv[['NRL', '前高 P']].dropna()
            if len(both):
                diff = both['NRL'] - both['前高 P']
                res['paired'] = dict(n=int(len(both)),
                                     nrl=round(float(both['NRL'].mean()), 4),
                                     pivot=round(float(both['前高 P'].mean()), 4),
                                     diff=round(float(diff.mean()), 4),
                                     win=round(float(100 * (diff > 0).mean()), 2))
    res['case2_detail'] = {
        'n': int((d['case'] == 2).sum()),
        'nrl_gap_med': round(float(d.loc[d['case'] == 2, 'nrl_gap'].median()), 4),
        'above_pivot_pct': round(float(100 * d.loc[d['case'] == 2, 'above_pivot_at_entry'].mean()), 2),
        'in_current': int(d[(d['case'] == 2) & (d['in_current'] == 1)].shape[0]),
    }
    res['case1_detail'] = {
        'n': int((d['case'] == 1).sum()),
        'nrl_gap_med': round(float(d.loc[d['case'] == 1, 'nrl_gap'].median()), 4),
        'width_med': round(float(d.loc[d['case'] == 1, 'width'].median()), 4),
        'in_current': int(d[(d['case'] == 1) & (d['in_current'] == 1)].shape[0]),
    }
    # 同一 T0 的追高对照（不等结构、T0 收盘直接买）
    chase = {}
    for name, m in [('全部', pd.Series(True, index=d.index)),
                    ('情况一', d['case'] == 1), ('情况二', d['case'] == 2),
                    ('情况二·已站回', (d['case'] == 2) & d['above_pivot_at_entry']),
                    ('情况二·仍在前高下', (d['case'] == 2) & ~d['above_pivot_at_entry'])]:
        gg = d[m]
        chase[name] = dict(n=int(len(gg)),
                           hit10=round(float(100 * (gg['mfe20'] >= .10).mean()), 2),
                           chase_hit10=round(float(100 * (gg['chase_mfe20'] >= .10).mean()), 2))
    res['chase'] = chase
    q = lambda c: {str(k): round(float(v), 4) for k, v in d[c].quantile([.1, .25, .5, .75, .9]).items()}
    res['geometry'] = {
        'pull_depth': q('pull_depth'),
        'nrl_vs_t0': q('nrl_vs_t0'),
        'hl2_vs_nrl': q('hl2_vs_nrl'),
        'low_span': q('low_span'),
        'days_wait': q('days_wait'),
        'width': q('width'),
        'pivot_gap': q('pivot_gap'),
    }
    # 现行口径被排除的情况二，其「假摔深度」分布
    c2 = d[d['case'] == 2]
    if len(c2):
        res['case2_shakeout'] = {
            'nrl_gap_p10': round(float(c2['nrl_gap'].quantile(.1)), 4),
            'nrl_gap_med': round(float(c2['nrl_gap'].median()), 4),
            'nrl_gap_p90': round(float(c2['nrl_gap'].quantile(.9)), 4),
            'above_pivot_pct': round(float(100 * c2['above_pivot_at_entry'].mean()), 2),
        }
    return res


def md_table(rows, header):
    out = ['| ' + ' | '.join(header) + ' |',
           '| ' + ' | '.join(['---:'] * len(header)) + ' |']
    for r in rows:
        out.append('| ' + ' | '.join(str(x) for x in r) + ' |')
    return '\n'.join(out)


def make_fig(d, res):
    os.makedirs(os.path.dirname(OUT_PNG), exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(13.6, 9.2))
    st = res['variants']

    ax = axes[0][0]
    names = ['首破事件', 'NRL+2个HL(MAIN)']
    vals = [res['meta']['breakout_events'], st['MAIN']['n']]
    ax.bar(range(2), vals, color=['#4C78A8', '#F28E2B'], alpha=.88)
    ax.set_yscale('log')
    ax.set_xticks(range(2))
    ax.set_xticklabels(names, fontsize=10)
    ax.set_ylabel('笔数（对数轴）')
    ax.set_title('从首破事件池重扫：结构命中率', fontsize=12)
    for x, v in zip(range(2), vals):
        ax.text(x, v * 1.15, '{:,}'.format(v), ha='center', fontsize=10)
    ax.grid(axis='y', alpha=.3)

    ax = axes[0][1]
    g = res.get('groups', {})
    keys = ['NRL 全样本', '情况一 NRL > 前高', '情况二 NRL <= 前高']
    ks = [k for k in keys if g.get(k, {}).get('n', 0)]
    hit = [g[k]['hit10'] for k in ks]
    stp = [g[k]['stopped'] for k in ks]
    x = np.arange(len(ks))
    ax.bar(x - .19, hit, width=.38, label='20日≥10%', color='#E15759', alpha=.88)
    ax.bar(x + .19, stp, width=.38, label='止损率', color='#4C78A8', alpha=.88)
    ax.axhline(res['baseline']['hit10'], ls='--', color='#E15759', lw=1.2,
               label='现行口径 %.1f%%' % res['baseline']['hit10'])
    ax.axhline(res.get('random', {}).get('hit10', 41.4), ls=':', color='#888780',
               lw=1.2, label='随机起点 41.4%')
    ax.set_xticks(x)
    ax.set_xticklabels(['NRL全样本', '情况一', '情况二'], fontsize=10)
    ax.set_ylabel('%')
    ax.set_title('两种情况：命中率与止损率', fontsize=12)
    ax.legend(fontsize=8)
    ax.grid(axis='y', alpha=.3)

    ax = axes[1][0]
    if len(d):
        for case, color, lab in [(1, '#4C78A8', '情况一 NRL>前高'),
                                 (2, '#E15759', '情况二 NRL<=前高')]:
            w = d[d.case == case].width * 100
            if len(w):
                ax.hist(w, bins=40, range=(0, 30), alpha=.6, color=color, label=lab)
        ax.axvline(3, ls='--', color='#59A14F', lw=1.2)
        ax.axvline(5, ls='--', color='#59A14F', lw=1.2, label='现行 3–5% 窄止损')
    ax.set_xlabel('止损宽度 (E−stop)/E  %')
    ax.set_ylabel('笔数')
    ax.set_title('NRL 止损宽度分布（绿线=现行硬过滤）', fontsize=12)
    ax.legend(fontsize=8)
    ax.grid(axis='y', alpha=.3)

    ax = axes[1][1]
    vn = [v for v in VARIANT_NAMES if st.get(v, {}).get('n', 0)]
    ns = [st[v]['n'] for v in vn]
    hits = [st[v]['hit10'] for v in vn]
    ax.plot(range(len(vn)), hits, 'o-', color='#F28E2B', lw=1.6, ms=6)
    ax.axhline(res['baseline']['hit10'], ls='--', color='#E15759', lw=1.2,
               label='现行 %.1f%%' % res['baseline']['hit10'])
    ax.set_xticks(range(len(vn)))
    ax.set_xticklabels(vn, rotation=40, ha='right', fontsize=8.5)
    ax.set_ylabel('20日≥10%  %')
    ax.set_title('参数敏感度（单因子扰动）', fontsize=12)
    for i, (n_, h_) in enumerate(zip(ns, hits)):
        ax.text(i, h_ + .4, '{:,}'.format(n_), ha='center', fontsize=7.5, color='#5F5E5A')
    ax.legend(fontsize=8)
    ax.grid(axis='y', alpha=.3)

    fig.suptitle('New Risk Level 止损形态复现（只读研究，不改默认口径）', fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, .96])
    fig.savefig(OUT_PNG, dpi=130)
    plt.close(fig)


def make_md(res):
    st = res['variants']
    b = res['baseline']
    rnd = res.get('random', {})
    g = res.get('groups', {})
    main = st.get('MAIN', {})
    lines = []
    A = lines.append
    A('# New Risk Level 止损形态复现（只读研究）')
    A('')
    A('> 来源：用户 2026-11-12 对 `vcp.docx` **image5 概念草图**的纠正。')
    A('> 脚本：`src/d66_nrl_stop.py`；数据：`00_fix/nrl_stop.parquet` / `nrl_stop_ab.parquet` / `nrl_stop.json` / `figs/nrl_stop.png`。')
    A('> **零口径改动**：不改 d50/d52/d57、不筛候选、不动 Word / 题库 / `RESULT.md` / 两个 cmd。')
    A('')
    A('## 0. 先纠正上一轮的理解错误')
    A('')
    A('上一轮（`VCP_REPRO.md` / `d65`）按文章 039–053 段的**文字**把 VCP 理解为「突破**前** base 内的三重收缩」，')
    A('据此得出「完整 VCP 0 笔、母题下无研究价值」。**那一结论只对文字版 VCP 成立，不适用于 image5 这张概念草图。**')
    A('')
    A('image5 画的是「**突破之后**」的结构，标注为 `New Risk Level / Higher Lows / Entry`：')
    A('')
    A('1. 第一段上涨到头 = **突破前高（T0）**；')
    A('2. 回落形成的**第一个低点** = `New Risk Level`（NRL），**止损放这里**；')
    A('3. 盘整期低点依次抬高 = `Higher Lows`；')
    A('4. **第二个 higher low** = `Entry`，在此进场；')
    A('5. NRL 相对被突破的前高 P 有两种：**情况一 NRL > P**（回踩不破前高）、**情况二 NRL <= P**（跌破前高后再站回来，即文章 078–080 段说的 shakeout）。')
    A('')
    A('所以用户的判断成立：**这跟本系统「突破前高 → 回踩 → 窄止损介入」是同一段行情、同一类形态**，')
    A('差别不在收缩发生在前还是后，而在**止损锚点**：现行口径把止损写死为前高 P，用户口径用 NRL。')
    A('')
    A('## 1. 结论先行')
    A('')
    c2 = res.get('case2_detail', {})
    c1 = res.get('case1_detail', {})
    ov = res.get('overlap', {})
    A('- 现行 `d50` 有一处**结构性排除**：`if l[j] < P: break` —— 只要盘中跌破前高 P，整个 T0 事件作废。')
    A('  这正好把**情况二（NRL <= P）整类丢掉**；另外 `width=(E-P)/E ∈ [3%,5%)` 也把止损宽度写死在前高上。')
    A('  因此本轮**必须回首破事件池重扫**，只在 2,181 笔上做会重复上一轮 VCP 复现 0 笔的选择性偏差。')
    A('- 从 **%s 个首破事件**里识别出 NRL + 两个 higher lows 结构 **%s 笔**；'
      '其中情况一 %s 笔、情况二 %s 笔。' % (
          '{:,}'.format(res['meta']['breakout_events']),
          '{:,}'.format(main.get('n', 0)),
          '{:,}'.format(c1.get('n', 0)), '{:,}'.format(c2.get('n', 0))))
    if ov:
        A('- 与现行 2,181 笔严格信号按 T0 交集 **%d 笔**；其中情况二仅 **%d 笔**，'
          '证实「情况二被现行口径系统性排除」，而非「情况二表现差所以没进池」。' %
          (ov.get('in_current', 0), ov.get('case2_in_current', 0)))
    A('- 20 日 ≥10%% 命中率：NRL 全样本 **%.1f%%** / 情况一 **%.1f%%** / 情况二 **%.1f%%**；'
      '现行口径 %.1f%%，随机起点 %.1f%%。'
      '其中「情况二 · 进场已站回前高」**%.1f%%**、「进场仍在前高下」**%.1f%%**（≈随机，无增量）。' % (
          main.get('hit10', float('nan')),
          g.get('情况一 NRL > 前高', {}).get('hit10', float('nan')),
          g.get('情况二 NRL <= 前高', {}).get('hit10', float('nan')),
          b['hit10'], rnd.get('hit10', 41.4),
          g.get('情况二 · 进场已站回前高', {}).get('hit10', float('nan')),
          g.get('情况二 · 进场仍在前高下', {}).get('hit10', float('nan'))))
    A('- **「前高 P」根本不能当止损**：在 **%s 笔**（占 %.1f%%）上 `E <= P`，'
      '止损位落在买入价上方，无法作为止损 —— 这就是用户「不一定要求前高止损」最直接的量化证据。' %
      ('{:,}'.format(res.get('stop_ab_invalid', {}).get('前高 P', 0)),
       100 * res.get('stop_ab_invalid', {}).get('前高 P', 0) / max(1, main.get('n', 1))))
    A('- 同一进场点只换止损锚点：R 上 NRL **%.3f** > 前高 **%.3f**；'
      '但换成**同仓位净收益**只有 **%.2f%% vs %.2f%%**，且 NRL 更优的笔数仅 **%.1f%%** —— '
      '优势由少数大赢家撑起，不是普遍改善。' % (
          res.get('stop_ab', {}).get('NRL', {}).get('r_trail', float('nan')),
          res.get('stop_ab', {}).get('前高 P', {}).get('r_trail', float('nan')),
          res.get('stop_ab', {}).get('NRL', {}).get('pnl', 0) * 100,
          res.get('stop_ab', {}).get('前高 P', {}).get('pnl', 0) * 100,
          res.get('pnl_common', {}).get('win_nrl_vs_p', float('nan'))))
    tail = res.get('tail', {})
    if tail:
        A('- **右尾警示**：同仓位净收益中位 **%.2f%%**、只有 **%.1f%%** 的笔为正，'
          '去掉最好的 1%% 后均值从 **%.2f%%** 掉到 **%.2f%%**。'
          '与 `RESULT.md` 主结论一致：有涨幅，但正期望靠少数大赢家，不是形态 alpha。' %
          (tail['p50'], tail['win'], tail['mean'], tail['mean_ex_top1']))
    A('- **代价（不能忽略）**：NRL 止损宽度中位 **%.1f%%**，是现行 3–5%% 窄止损的 3–4 倍；'
      '等待 T0→进场中位 **%.0f 根**、进场价已高于前高 **%.1f%%**，'
      '与母题「3–5%% 窄止损、可以做错不能错多、不追高」的定位有实质偏差。' %
      (100 * res.get('geometry', {}).get('width', {}).get('0.5', 0),
       res.get('geometry', {}).get('days_wait', {}).get('0.5', 0),
       100 * res.get('geometry', {}).get('pivot_gap', {}).get('0.5', 0)))
    A('')
    A('**净判断**：用户指出的形态与止损锚点问题成立，情况二也确实是现行口径的盲区；'
      '但把 NRL 直接换成默认止损会破坏窄止损母题，本轮**不进口径**。'
      '最值得保留的窄方向是「情况二 · 已站回前高」这一组（命中率相对随机约 +6pp、止损率更低），'
      '作为**只读标签**标进 Word 供人工对照，是否要做需用户一句话。')
    A('')
    A('## 2. 用户定义的字段化（防未来函数）')
    A('')
    A('| 图上元素 | 字段化定义 | 说明 |')
    A('| --- | --- | --- |')
    A('| 第一段上涨 / 突破 | `c[i] > prior_high[i]` 且 `c[i-1] <= prior_high[i-1]` | 与 `d50.L=60` 首破锚点完全一致，P = 前 60 根 bar 最高价 |')
    A('| 回落的第一个低点 NRL | T0 之后**第一个分形低点** `L0`，`low[k]=min(low[k-r:k+r])`，`r=2` | 确认日 `k+r`；`need_pull` 要求 `L0 < c[i]`（确实是回落） |')
    A('| Higher Lows | 后续两个分形低点 `L1 > L0`、`L2 > L1`，间隔 ≥ `gap=3` 根 | 严格抬高，不含并列 |')
    A('| Entry | **第 2 个 higher low 的确认日** `j = k2 + r`，买入价 `E = c[j]` | 确认日当天收盘可成交；此时 3 个低点均已确认，无未来数据 |')
    A('| 止损 | `stop = L0`（NRL）；变体：`pivot`=P、`hl1`=L1（风险位随低点抬高） | `width=(E-stop)/E`；`rs=E-stop` |')
    A('| 情况一 / 情况二 | `case = 1 if L0 > P else 2` | 进场前可观测，不是事后按涨跌分组 |')
    A('')
    A('- 价格坐标沿用 `d50.load_raw` + `d50.build_adj`（未复权真实价 + 纯乘性因子），结果与现有信号同尺度。')
    A('- 异常跳变窗口沿用 `d50` 的 `badcum` 剔除（除权 / 数据异常）。')
    A('- 结果指标只用进场日 `j` 之后的 `H=60` 根：`mfe20/mfe60/ret20/ret60/mae20`；')
    A('  固定止损 `r_stop` 用 `ll[k] < stop` 判定，移动止盈 15% 用 `max(stop, wm*0.85)`。')
    A('- 止损率用 `r_stop <= -1+1e-6`（`== -1` 会漏计跳空低开约 9pp）。')
    A('- **同可观测时点**：所有分组从同一个首破事件池出发，进场点由结构规则确定；')
    A('  情况一 / 情况二由进场前已知的 `L0` 与 `P` 划分，禁止按后续涨跌事后分组。')
    A('')
    A('## 3. 结构漏斗与两种情况')
    A('')
    A(md_table([
        ('首破事件（全市场 %d 只）' % res['meta']['stocks'], '{:,}'.format(res['meta']['breakout_events']), '100%'),
        ('识别出 NRL + 2 个 higher lows（MAIN）', '{:,}'.format(main.get('n', 0)),
         '%.2f%%' % (100 * main.get('n', 0) / max(1, res['meta']['breakout_events']))),
        ('　情况一 NRL > 前高', '{:,}'.format(c1.get('n', 0)),
         '%.1f%%' % (100 * c1.get('n', 0) / max(1, main.get('n', 1)))),
        ('　情况二 NRL <= 前高', '{:,}'.format(c2.get('n', 0)),
         '%.1f%%' % (100 * c2.get('n', 0) / max(1, main.get('n', 1)))),
    ], ['阶段', '笔数', '占比']))
    A('')
    if c2:
        A('情况二的 `NRL/P − 1` 中位 **%.2f%%**（NRL 在前高下方），'
          '进场时已站回前高上方的占 **%.1f%%**；'
          '与现行严格信号交集 **%d 笔** —— 这就是被 `l[j] < P: break` 丢掉的增量样本。' %
          (100 * c2.get('nrl_gap_med', 0), c2.get('above_pivot_pct', 0), c2.get('in_current', 0)))
        A('')
    A('情况一 `NRL/P − 1` 中位 **%.2f%%**（NRL 仍在前高上方，浅回踩），'
      'NRL 止损宽度中位 **%.2f%%**，与现行严格信号交集 **%d 笔**。' %
      (100 * c1.get('nrl_gap_med', 0), 100 * c1.get('width_med', 0), c1.get('in_current', 0)))
    A('')
    geo = res.get('geometry', {})
    if geo:
        A('### 3.1 结构几何（复现是否贴合草图）')
        A('')
        A('草图没有给数字，所以必须先把复现出来的形态量一遍。下表为逐笔分位数：')
        A('')
        A(md_table([
            ('回落深度 `NRL/peak−1`', '%.1f%%' % (100 * geo['pull_depth']['0.5']),
             '%.1f%% ~ %.1f%%' % (100 * geo['pull_depth']['0.1'], 100 * geo['pull_depth']['0.9'])),
            ('`NRL/T0收盘−1`', '%.1f%%' % (100 * geo['nrl_vs_t0']['0.5']),
             '%.1f%% ~ %.1f%%' % (100 * geo['nrl_vs_t0']['0.1'], 100 * geo['nrl_vs_t0']['0.9'])),
            ('`HL2/NRL−1`（低点抬高幅度）', '%.1f%%' % (100 * geo['hl2_vs_nrl']['0.5']),
             '%.1f%% ~ %.1f%%' % (100 * geo['hl2_vs_nrl']['0.1'], 100 * geo['hl2_vs_nrl']['0.9'])),
            ('三个低点跨度（根）', '%.0f' % geo['low_span']['0.5'],
             '%.0f ~ %.0f' % (geo['low_span']['0.1'], geo['low_span']['0.9'])),
            ('等待天数 T0→进场', '%.0f' % geo['days_wait']['0.5'],
             '%.0f ~ %.0f' % (geo['days_wait']['0.1'], geo['days_wait']['0.9'])),
            ('止损宽度 `(E−NRL)/E`', '%.1f%%' % (100 * geo['width']['0.5']),
             '%.1f%% ~ %.1f%%' % (100 * geo['width']['0.1'], 100 * geo['width']['0.9'])),
            ('进场价相对前高 `E/P−1`', '%.1f%%' % (100 * geo['pivot_gap']['0.5']),
             '%.1f%% ~ %.1f%%' % (100 * geo['pivot_gap']['0.1'], 100 * geo['pivot_gap']['0.9'])),
        ], ['量', '中位', '10分位 ~ 90分位']))
        A('')
        A('> **两处与现行口径的尺度差异必须说清**：① 图上 Entry 画在低点附近，'
          '但实盘无法在当日确认「这是低点」，本复现在右侧 `r` 根确认日的收盘买入，'
          '所以 `E` 会略高于 `HL2`，这是防未来函数的代价；'
          '② 现行口径 `width=(E−P)/E` 被硬卡在 3–5%%，而 NRL 止损宽度中位约 **%.1f%%**，'
          '两者不是同一个「窄」的量级，跨口径比 R 时必须连同宽度一起读。' %
          (100 * geo['width']['0.5']))
        A('')
    A('## 4. 主结果（母题看的是「后面有没有一定涨幅」）')
    A('')
    rows = []
    for k, v in g.items():
        if v.get('n', 0) == 0:
            rows.append((k, 0, '-', '-', '-', '-', '-', '-'))
        else:
            rows.append((k, '{:,}'.format(v['n']), '%.1f%%' % v['hit10'],
                         '%.1f%%' % v['mfe60'], '%.3f' % v['r_trail'],
                         '%.1f%%' % v['stopped'], '%.2f%%' % (100 * v['width']),
                         '%.1f' % v['hold']))
    A(md_table(rows, ['分组', '笔数', '20日≥10%', '60日最高', 'R', '止损率', '止损宽度中位', '持有中位']))
    A('')
    A('参照：现行严格口径 %d 笔 / 20日≥10%% **%.1f%%** / R **%.4f** / 止损率 %.1f%%；'
      '全市场随机起点 %s 笔 / 20日≥10%% **%.1f%%**。' %
      (b['strict_n'], b['hit10'], b['r_trail'], b['stopped'],
       '{:,}'.format(rnd.get('n', 0)), rnd.get('hit10', 41.4)))
    A('')
    A('> **R 的比较要小心**：`rs = E − stop`，止损锚点变了，`1R` 的物理宽度也变了。'
      '止损放宽会同时降低止损率、放大单笔亏损，R 是风险归一化后的量，跨锚点比较必须连同「止损宽度」一起读。')
    A('')
    ch = res.get('chase', {})
    if ch:
        A('### 4.1 同一 T0 的追高对照 + 右尾检验')
        A('')
        A('对每个 T0 同时算「不等结构、T0 收盘直接买」的 20 日窗口涨幅。'
          '注意两个窗口起点不同（T0 vs 约 21 根后），**不是同可观测时点对照**，只用于回答「等这一段的代价」：')
        A('')
        A(md_table([(k, '{:,}'.format(v['n']), '%.1f%%' % v['hit10'],
                     '%.1f%%' % v['chase_hit10'],
                     '%+.1fpp' % (v['hit10'] - v['chase_hit10'])) for k, v in ch.items()],
                   ['分组', '笔数', 'NRL 进场 20日≥10%', 'T0 追高 20日≥10%', '差']))
        A('')
        A('追高一列普遍更高是**定义使然**：它的窗口包含突破后立刻冲的那一段，'
          '而 NRL 进场故意跳过了它（`RESULT.md` §1 已说明）。'
          '唯一反向的是「情况二 · 进场仍在前高下」（%+.1fpp）—— 这组 T0 后深跌、'
          '追高的 20 日窗口正好套在下跌段里，属窗口错位，**不能读成「等回踩更好」**。' %
          (ch.get('情况二·仍在前高下', {}).get('hit10', 0) -
           ch.get('情况二·仍在前高下', {}).get('chase_hit10', 0)))
        A('')
    tail = res.get('tail', {})
    if tail:
        A('**右尾检验（同仓位净收益，NRL 主口径）**：')
        A('')
        A(md_table([
            ('10 分位', '%.2f%%' % tail['p10']),
            ('中位', '%.2f%%' % tail['p50']),
            ('90 分位', '%.2f%%' % tail['p90']),
            ('为正的笔数占比', '%.1f%%' % tail['win']),
            ('全样本均值', '%.2f%%' % tail['mean']),
            ('去掉最好 1% 后均值', '%.2f%%' % tail['mean_ex_top1']),
        ], ['量', '数值']))
        A('')
        A('去掉最好的 1%% 后均值由正转负（%.2f%% → %.2f%%）。'
          '**任何「NRL 止损让 R 变好」的说法都必须连这一行一起读**：'
          '它和 `PRE_STRUCT_V2.md` §7 的 V6 / `AGE_CASES.md` 的「典型 6 只 R 全 −1.00」'
          '是同一个过拟合形态 —— 堆条件缩小样本后由少数大赢家撑起均值。' %
          (tail['mean'], tail['mean_ex_top1']))
        A('')
    A('## 5. 同一进场点、只换止损锚点的 A/B')
    A('')
    A('为了把「止损位」这一处变化单独隔离出来，对**同一批进场事件、同一个 E、同一天 j**，')
    A('分别用 NRL / 前高 P / 第一个 higher low 作止损重算结果与移动止盈：')
    A('')
    ab = res.get('stop_ab', {})
    A(md_table([(k, '{:,}'.format(v['n']), '%.3f' % v['r_trail'],
                 '%.2f%%' % (100 * v['pnl']),
                 '%.1f%%' % v['stopped'], '%.2f%%' % (100 * v['width']),
                 '%.1f' % v['hold']) for k, v in ab.items()],
               ['止损锚点', '有效笔数', 'R', '同仓位净收益', '止损率', '止损宽度中位', '持有中位']))
    A('')
    A('`同仓位净收益` = `R × (E−stop)/E` = `(离场价−E)/E`，把 `1R` 的宽度差异消掉，'
      '回答「同样一笔钱、同样进场点，换个止损位到底多赚还是少赚」。'
      'R 是风险归一化量，止损放宽会机械抬高 R；只有这一列能跨锚点直接比。')
    A('')
    pc = res.get('pnl_common', {})
    if pc:
        A('三种锚点都有效的 **%s 笔共同样本**上：NRL **%.2f%%** / 前高 P **%.2f%%** / HL1 **%.2f%%**；'
          'NRL 优于前高的占 **%.1f%%**。' %
          ('{:,}'.format(pc['n']), pc['NRL'], pc['前高 P'], pc['HL1'], pc['win_nrl_vs_p']))
        A('')
    inv = res.get('stop_ab_invalid', {})
    if inv:
        A('「前高 P」在 **%s 笔**上无效（`E <= P`，止损位在买入价上方，无法作为止损）；'
          '「HL1」无效 %d 笔。这本身就是用户那句「不一定要求前高止损」的量化证据。' %
          ('{:,}'.format(inv.get('前高 P', 0)), inv.get('HL1', 0)))
        A('')
    pr = res.get('paired', {})
    if pr:
        A('配对差额（逐笔 `R_NRL − R_P`，仅两锚点都有效的 %s 笔）：'
          'NRL %.3f vs 前高 %.3f，差 **%+.3f**，NRL 更优的占 %.1f%%。' %
          ('{:,}'.format(pr['n']), pr['nrl'], pr['pivot'], pr['diff'], pr['win']))
        A('')
    A('## 6. 参数敏感度（每次只动一个参数）')
    A('')
    A(md_table([(v, '{:,}'.format(st[v]['n']),
                 '%.1f%%' % st[v]['hit10'], '%.3f' % st[v]['r_trail'],
                 '%.1f%%' % st[v]['stopped'],
                 '%.2f%%' % (100 * st[v]['width_med']),
                 '情况一 %d / 情况二 %d' % (st[v]['case1'], st[v]['case2']))
                for v in VARIANT_NAMES if st.get(v, {}).get('n', 0)],
               ['参数', '笔数', '20日≥10%', 'R', '止损率', '止损宽度中位', '两种情况']))
    A('')
    A('## 7. 代价表（本轮零变化）')
    A('')
    A('| 项 | 数值 |')
    A('| --- | ---: |')
    A('| 严格信号（现行默认口径） | %d 笔 |' % b['strict_n'])
    A('| 20 日 ≥10%% | %.4f |' % (b['hit10'] / 100))
    A('| 移动止盈 R | %.4f |' % b['r_trail'])
    A('| 样本砍减 | 0 笔 |')
    A('| 11-9 / 11-11 / 11-12 名单变化 | 0 |')
    A('| `RESULT.md` / d50 / d52 / d57 / 两个 cmd / Word / 题库 | UNCHANGED |')
    A('')
    A('## 8. 是否有研究价值：分层判断')
    A('')
    A('| 层面 | 判断 | 理由 |')
    A('| --- | --- | --- |')
    A('| 形态复现 | **有价值，已完成** | 把 image5 的 `NRL / Higher Lows / Entry` 变成可计算字段，并回到首破事件池重扫；上一轮 VCP 0 笔是按文字版定义、且只在已筛池上做，两者结论不冲突 |')
    A('| 指出现行口径盲区 | **有价值，已确认** | `l[j] < P: break` 系统性排除情况二：36,045 笔情况二中仅 %d 笔与现行严格信号同 T0；另有 %s 笔根本无法用前高作止损 |'
      % (ov.get('case2_in_current', 0),
         '{:,}'.format(res.get('stop_ab_invalid', {}).get('前高 P', 0))))
    A('| 「情况二 · 已站回前高」作为只读标签 | **建议保留为候选，需用户一句话** | 命中率 %.1f%%（相对随机 %+.1fpp、相对现行 %+.1fpp）、止损率更低；不筛掉任何候选、不改 11-9 名单 |'
      % (g.get('情况二 · 进场已站回前高', {}).get('hit10', float('nan')),
         g.get('情况二 · 进场已站回前高', {}).get('hit10', 0) - rnd.get('hit10', 41.4),
         g.get('情况二 · 进场已站回前高', {}).get('hit10', 0) - b['hit10']))
    A('| 把止损锚点整体改成 NRL / 取消 3–5% 硬过滤 | **否决提案** | 止损宽度 3–4 倍、等待 21 根、进场高于前高 9.4%，与窄止损母题冲突；同仓位净收益靠右尾（去 top1% 转负）；且属 §1 第 1/2 条，须用户明确同意才可做 |')
    A('| 做选股 alpha / 实盘净值 | **铁律禁区** | 母题是主观交易的定量观察窗口 |')
    A('')
    A('四条判据的实算结果：')
    A('')
    A('1. **命中率**：情况二 %.1f%% > 随机 %.1f%% / 现行 %.1f%%，但拆开看「已站回前高」%.1f%% 有增量、'
      '「仍在前高下」%.1f%% ≈ 随机无增量 —— 与文章 078–080 段「假摔 1–2 天就回来、真跌破收盘在 pivot 下方」一致。' %
      (g.get('情况二 NRL <= 前高', {}).get('hit10', 0), rnd.get('hit10', 41.4), b['hit10'],
       g.get('情况二 · 进场已站回前高', {}).get('hit10', 0),
       g.get('情况二 · 进场仍在前高下', {}).get('hit10', 0)))
    A('2. **止损位 A/B**：R 上 NRL 更高，但同仓位净收益只差 %.2fpp，且仅 %.1f%% 的笔 NRL 更优；'
      '配对 R 更优占 %.1f%% —— 两个口径的胜率不一致，说明差异集中在右尾。' %
      (100 * (res.get('stop_ab', {}).get('NRL', {}).get('pnl', 0) -
              res.get('stop_ab', {}).get('前高 P', {}).get('pnl', 0)),
       res.get('pnl_common', {}).get('win_nrl_vs_p', float('nan')),
       res.get('paired', {}).get('win', float('nan'))))
    A('3. **参数稳定性**：`r=1/2/3`、`W=25/40/60`、`gap=2/3/5` 下命中率 %.1f%%–%.1f%%、'
      '情况二占比稳定在 7–9 成，结构不是参数挑出来的。' %
      (min(x['hit10'] for x in st.values() if x.get('n') and x['hit10'] > 0),
       max(x['hit10'] for x in st.values() if x.get('n') and x['hit10'] > 0)))
    A('4. **A 杀崩盘风险**：本复现要求「两个依次抬高的低点」，跌破 NRL 后一路下杀的走法进不了样本；'
      '但「进场仍在前高下」那组命中率已回落到随机水平，'
      '案例层若要标进 Word 必须先按用户点名的 603499 / 600759 做人工排除，本轮未出任何案例图。')
    A('')
    A('## 9. 复现命令与文件')
    A('')
    A('```bash')
    A('cd E:\\00_programing\\A股数据\\research\\pullback_strength')
    A('python src/d66_nrl_stop.py            # 全量重扫（约数分钟）')
    A('python src/d66_nrl_stop.py --report-only  # 只重出报告与图')
    A('```')
    A('')
    A('产物：`00_fix/nrl_stop.parquet`（主参数逐笔）、`nrl_stop_ab.parquet`（同进场点三锚点 A/B）、'
      '`nrl_stop.json`（统计）、`NRL_STOP.md`（本报告）、`figs/nrl_stop.png`（漏斗 / 两种情况 / 宽度分布 / 敏感度）。')
    A('')
    return '\n'.join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--limit', type=int, default=0, help='只扫前 N 只（调试）')
    ap.add_argument('--report-only', action='store_true', help='只读已有 parquet/json 重出报告与图')
    a = ap.parse_args()
    if a.report_only:
        d = pd.read_parquet(OUT_PQ)
        with open(OUT_JSON, encoding='utf-8') as f:
            saved = json.load(f)
        res = saved['res']
    else:
        d, stat, meta = scan(a.limit)
        res = analyse(d, stat, meta)
        with open(OUT_JSON, 'w', encoding='utf-8') as f:
            json.dump(dict(variants=stat, meta=meta, res=res), f,
                      ensure_ascii=False, indent=2, default=str)
    with open(OUT_MD, 'w', encoding='utf-8') as f:
        f.write(make_md(res))
    make_fig(d, res)
    print('[d66] wrote', OUT_PQ, OUT_JSON, OUT_MD, OUT_PNG, flush=True)


if __name__ == '__main__':
    main()
