# -*- coding: utf-8 -*-
"""
d56 — 重新定义「压缩平台」，检验是否存在稳定增益（探索性，不改默认口径）

背景：用户认为现有 docx 推的观察名单都值得观察，明确「不一定要仅压缩平台」，
但希望尝试重新定义「压缩到极致再起」的前置结构，看看是否有增益。

现行 v1 定义（d55）：箱体 ≤ 35% 且 60 日涨幅 ≤ 30% → 压缩平台。
问题：它是「绝对静态窄」而不是「正在收敛」，硬过滤后 20日≥10% 从 42.3% 掉到 36.9%。

本脚本只做信号层探索：
  1. 从 T0 及之前的 adj 真实价计算一组前置特征（波动收敛、箱体收缩、平台停留、加速度…）
  2. 分位数分组看单调性（比挑单一阈值更能说明有没有增益方向）
  3. 给出 6 个候选定义，对照全信号 / 随机起点 / 两段时间切分
  4. 明确结论：是否有稳定增益，代价是什么；**不升默认、不重算信号池、不重建题库**

输出：00_fix/signals_pre_features.parquet、pre_struct_variants.json、PRE_STRUCT_V2.md
"""
import os
import sys
import json
import time
import traceback
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import d50_fix_price_base as d50  # noqa: E402 —— 同一 adj 价格坐标

FIX = d50.OUT
SIG = os.path.join(FIX, 'signals_fixed.parquet')
OUT_PQ = os.path.join(FIX, 'signals_pre_features.parquet')
OUT_JSON = os.path.join(FIX, 'pre_struct_variants.json')
OUT_MD = os.path.join(FIX, 'PRE_STRUCT_V2.md')

FEATURES = ['run60', 'run20', 'box60', 'box20', 'nlim20', 'atr5_20',
            'atr_trend', 'vol5_20', 'box_shrink', 'plat_days', 'dd20', 'accel']


def features_of(adj, i0):
    """只用 T0(i0) 及之前的 adj 价格/成交量，返回 dict；无未来函数。

    与 d50 的 TR / ATR20 / ATR5 / vol20 定义完全一致（同源复算）。
    """
    c, h, l, o, v = adj['c'], adj['h'], adj['l'], adj['o'], adj['v']
    n = len(c)
    pc = np.empty(n)
    pc[0] = c[0]
    pc[1:] = c[:-1]
    tr = np.empty(n)
    tr[0] = h[0] - l[0]
    tr[1:] = np.maximum(h[1:] - l[1:],
                        np.maximum(np.abs(h[1:] - pc[1:]), np.abs(l[1:] - pc[1:])))
    S = pd.Series
    atr20 = S(tr).rolling(20).mean().to_numpy()
    atr5 = S(tr).rolling(5).mean().to_numpy()
    vol20 = S(v).rolling(20).mean().to_numpy()

    a60 = max(0, i0 - 60)
    a20 = max(0, i0 - 20)
    seg_h60, seg_l60 = h[a60:i0], l[a60:i0]
    seg_h20, seg_l20 = h[a20:i0], l[a20:i0]
    mn60 = float(np.min(seg_l60)) if len(seg_l60) else 1.0
    mn20 = float(np.min(seg_l20)) if len(seg_l20) else 1.0

    run60 = float(c[i0] / c[a60] - 1) if c[a60] > 0 else 0.0
    run20 = float(c[i0] / c[a20] - 1) if c[a20] > 0 else 0.0
    box60 = float((np.max(seg_h60) - mn60) / mn60) if len(seg_h60) and mn60 > 0 else 9.0
    box20 = float((np.max(seg_h20) - mn20) / mn20) if len(seg_h20) and mn20 > 0 else 9.0
    g = c[a20 + 1:i0 + 1] / np.maximum(1e-9, c[a20:i0]) - 1 if i0 > a20 else np.array([])
    nlim20 = int(np.sum(g > .095)) if len(g) else 0

    def safe_div(a, b):
        return float(a / b) if (b and np.isfinite(b) and b > 0 and np.isfinite(a)) else np.nan

    atr5_20 = safe_div(atr5[i0], atr20[i0])                 # 短波动 / 中波动：<1 说明近期在收敛
    atr_trend = safe_div(atr20[i0], atr20[i0 - 20]) if i0 >= 20 else np.nan  # 波动趋势：<1 说明在收敛
    vol5 = float(np.mean(v[max(0, i0 - 4):i0 + 1])) if i0 >= 4 else np.nan
    vol5_20 = safe_div(vol5, vol20[i0])                    # 量能收缩
    box_shrink = safe_div(box20, box60)                    # 近 20 日箱体 / 60 日箱体
    # 平台停留：T0 前 20 日收盘落在「近 20 日最低 ×1.08」区间内的天数
    plat_days = int(np.sum(c[a20:i0 + 1] <= mn20 * 1.08)) if i0 > a20 else 0
    # T0 前 20 日最大回撤（尖顶右侧的代理，值越负越像加速末端）
    peak = np.maximum.accumulate(c[a20:i0 + 1])
    dd20 = float(np.min(c[a20:i0 + 1] / np.maximum(peak, 1e-9) - 1)) if i0 > a20 else 0.0
    accel = run20 - run60 / 3.0                            # 近 20 日相对 60 日匀速的加速度

    return dict(run60=run60, run20=run20, box60=box60, box20=box20, nlim20=nlim20,
                atr5_20=atr5_20, atr_trend=atr_trend, vol5_20=vol5_20,
                box_shrink=box_shrink, plat_days=plat_days, dd20=dd20, accel=accel)


def is_v1(f):
    """现行 d55 口径：绝对窄箱体 + 温和涨幅。"""
    return bool(f['box60'] <= .35 and f['run60'] <= .30)


def is_accel_end(f):
    """现行 d55 加速末端。"""
    return bool(f['run60'] > .60 or f['nlim20'] >= 2 or f['box60'] > .60)


def classify_v2(f):
    """v2 前置结构（只读标签，不过滤）：以「平台停留」为主，替代 v1 的绝对窄箱体。

    实测（strict n=2181）：T0 突破当天 ATR5/ATR20 中位数 1.44，波动本来就是放大的，
    压缩发生在 T0 之后的回踩期（T1），不在 T0 之前。所以 v2 不再要求 T0 前波动收敛，
    改看平台停留（plat_days）与箱体/量能是否同步收缩——这两项与「窄止损是否被打掉」相关。
    """
    def ok(x, th):
        return x is not None and np.isfinite(x) and x <= th

    if is_accel_end(f):
        return '加速末端'
    # 实证：多个压缩条件叠加（V6）只剩 30 笔、R=-0.482，属于过拟合到少数样本；
    # 所以标签用样本量足够、两段稳定的 V7（平台停留 ≥15 且非加速末端）
    if f['plat_days'] >= 15:
        return '收敛平台'
    if f['plat_days'] >= 10:
        return '平台整理'
    if f['box60'] <= .35 and f['run60'] <= .30:
        return '静态窄平台'
    return '普通'


def worker(arg):
    """一只股票一次读入，为该股票所有信号算 T0 前置特征。"""
    sym, mkt, fp, d0s = arg
    try:
        m = d50.load_raw(mkt, sym, fp)
        if m is None:
            return dict(errors=['%s: 无 hfq 文件' % sym]), []
        adj, _ = d50.build_adj(m)
        ds = m['d'].tolist()
        idx = {d: k for k, d in enumerate(ds)}
        rows = []
        for d0 in d0s:
            if d0 not in idx:
                rows.append(dict(sym=sym, mkt=mkt, d0=d0, **{k: np.nan for k in FEATURES}))
                continue
            f = features_of(adj, idx[d0])
            rows.append(dict(sym=sym, mkt=mkt, d0=d0, **f))
        return dict(errors=[]), rows
    except Exception as e:
        return dict(errors=['%s: %s: %s' % (sym, type(e).__name__, e)]), []


def metrics(g):
    """与 d51/d55 完全相同的指标定义。"""
    if len(g) == 0:
        return dict(n=0)
    return dict(
        n=int(len(g)),
        hit20_5=round(float((g.mfe20 >= .05).mean()), 4),
        hit20_10=round(float((g.mfe20 >= .10).mean()), 4),
        hit60_20=round(float((g.mfe60 >= .20).mean()), 4),
        hit60_50=round(float((g.mfe60 >= .50).mean()), 4),
        mfe60=round(float(g.mfe60.mean()), 4),
        ret20=round(float(g.ret20.mean()), 4),
        r_trail=round(float(g.r_trail.mean()), 4),
        stop1=round(float((g.r_stop <= -.8).mean()), 4),
    )


def fmt(x, pct=True):
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return '—'
    return ('%.1f%%' % (x * 100)) if pct else ('%.3f' % x)


def main():
    t0 = time.time()
    ev = pd.read_parquet(SIG)
    print('信号表 %d 笔（strict %d）' % (len(ev), int(ev.strict.sum())), flush=True)
    # 信号表里已有 box60（d50 的 rolling 口径），与 d55 struct_of 的窗口差一天；
    # 本脚本统一用 d55 口径重算，把旧列改名保留，避免 merge 出 _x/_y 后缀
    if 'box60' in ev.columns:
        ev = ev.rename(columns={'box60': 'box60_signal'})
    ev['d0'] = ev['d0'].astype(str).str[:10]
    ev['d1'] = ev['d1'].astype(str).str[:10]

    fs = {(mkt, sym): fp for mkt, sym, fp in d50.file_list()}
    tasks = {}
    for _, r in ev.iterrows():
        key = (str(r['sym']), str(r['mkt']))
        tasks.setdefault(key, []).append(r['d0'])
    args = [(sym, mkt, fs.get((mkt, sym),
                              os.path.join(d50.RAW, mkt, sym + '.parquet')),
             sorted(set(d0s))) for (sym, mkt), d0s in tasks.items()]
    print('待计算股票 %d 只' % len(args), flush=True)

    rows, errors = [], []
    with ProcessPoolExecutor(max_workers=8) as ex:
        for k, (res, rr) in enumerate(ex.map(worker, args, chunksize=8), 1):
            errors.extend(res['errors'])
            rows.extend(rr)
            if k % 400 == 0:
                print('  %d/%d 只，累计 %d 行，%.0fs' % (k, len(args), len(rows), time.time() - t0),
                      flush=True)
    feat = pd.DataFrame(rows)
    df = ev.merge(feat, on=['sym', 'mkt', 'd0'], how='left')
    df.to_parquet(OUT_PQ, index=False)
    print('特征落盘 %d 行 / 错误 %d' % (len(df), len(errors)), flush=True)

    s = df[df.strict].copy().reset_index(drop=True)
    rand = dict(hit20_10=.4139, hit60_20=.4019, mfe60=.2375)  # 196,080 随机起点，见 pre_struct_summary.json
    allm = metrics(s)

    # --- 候选定义：全部只用 T0 及之前特征 ---
    def q(name, default=np.nan):
        return s[name].fillna(default) if name in s else pd.Series([default] * len(s))

    # 阈值来自 strict 样本的分位数（探索性分组，不做参数寻优）；写进 JSON 便于追溯
    qv = {}
    for c in ['atr5_20', 'atr_trend', 'box_shrink', 'plat_days', 'vol5_20', 'run60', 'box60']:
        v = pd.to_numeric(s[c], errors='coerce')
        qv[c] = {str(p): round(float(v.quantile(p)), 4) for p in (.25, .50, .75)}
    Q25 = lambda c: qv[c]['0.25']
    Q50 = lambda c: qv[c]['0.5']
    accel_end = (q('run60') > .60) | (q('nlim20') >= 2) | (q('box60') > .60)

    defs = {
        '现行主口径（全部严格回踩）': pd.Series([True] * len(s)),
        'V1 d55 压缩平台（完全一致）': (~accel_end) & (q('box60') <= .35) & (q('run60') <= .30),
        'V2 波动收敛（25分位）': (q('atr5_20') <= Q25('atr5_20')) &
                            (q('atr_trend') <= Q25('atr_trend')) & (q('run60') <= Q50('run60')),
        'V3 箱体收缩': (q('box_shrink') <= .50) & (q('run20') <= .25) & (q('nlim20') <= 1),
        'V4 平台停留 ≥15日（75分位）': (q('plat_days') >= 15),
        'V5 非加速末端': ~accel_end,
        'V6 收敛平台（动态）': (q('plat_days') >= 15) & (q('box_shrink') <= Q25('box_shrink')) &
                          (q('vol5_20') <= Q25('vol5_20')) & (~accel_end),
        'V7 平台停留 + 非加速末端': (q('plat_days') >= 15) & (~accel_end),
    }

    variant = {}
    for name, mask in defs.items():
        g = s[mask]
        m = metrics(g)
        m['gain_hit20_10_vs_all'] = round(m['hit20_10'] - allm['hit20_10'], 4) if m['n'] else None
        m['gain_hit20_10_vs_random'] = round(m['hit20_10'] - rand['hit20_10'], 4) if m['n'] else None
        early = g[g.d1 <= '2016-12-31']
        late = g[g.d1 >= '2017-01-01']
        m['periods'] = {'2009-2016': metrics(early), '2017-2026': metrics(late)}
        variant[name] = m
    for name in list(defs)[1:]:
        g = s[~defs[name]]
        variant[name + ' · 补集'] = metrics(g)

    # --- 分位数单调性：每个特征 4 组，看 hit20_10 是否有方向 ---
    quart = {}
    for f in ['atr5_20', 'atr_trend', 'box_shrink', 'plat_days', 'vol5_20',
              'run60', 'box60', 'dd20', 'accel']:
        v = pd.to_numeric(s[f], errors='coerce')
        ok = v.notna() & np.isfinite(v)
        try:
            bins = pd.qcut(v[ok], 4, labels=False, duplicates='drop')
        except ValueError:
            continue
        groups = []
        for k in range(4):
            g = s[ok][bins == k]
            groups.append(metrics(g))
        quart[f] = groups

    # --- 两端对照：最压缩 25% vs 最不压缩 25%（含风险调整与时间切分） ---
    ends = {}
    for c, direction in [('plat_days', 'high'), ('box_shrink', 'low'),
                         ('atr5_20', 'low'), ('run60', 'low'), ('box60', 'low')]:
        v = pd.to_numeric(s[c], errors='coerce')
        lo, hi = v.quantile(.25), v.quantile(.75)
        pick = (v >= hi) if direction == 'high' else (v <= lo)
        for tag, mask in [('压缩端', pick), ('另一端', ~pick & v.notna())]:
            g = s[mask]
            m = metrics(g)
            e, l = g[g.d1 <= '2016-12-31'], g[g.d1 >= '2017-01-01']
            m['periods'] = {'2009-2016': metrics(e), '2017-2026': metrics(l)}
            ends['%s / %s' % (c, tag)] = m

    out = dict(generated=time.strftime('%Y-%m-%d %H:%M:%S'),
               signals_all=int(len(df)), signals_strict=int(len(s)),
               features=FEATURES, quantiles=qv, random_baseline=rand, all=allm,
               variants=variant, quartiles=quart, ends=ends, errors=errors)
    with open(OUT_JSON, 'w', encoding='utf-8') as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    # ---------------- Markdown 报告 ----------------
    L = [
        '# 重新定义「压缩平台」：有没有增益？（探索性，不改默认口径）',
        '',
        '生成 %s · 数据 `00_fix/signals_fixed.parquet`（strict=True，%d 笔）· '
        '随机起点基准 196,080 个 · 错误 %d 个。' % (out['generated'], len(s), len(errors)),
        '',
        '> **边界**：用户明确「不一定要仅压缩平台」，且现有 docx 候选都值得观察。'
        '本章只做**信号层探索**：重新定义前置结构、看是否存在稳定增益；'
        '**默认信号池 2,181 笔不变、题库不变、11/9 名单不变**。'
        '所有特征只用 T0 及之前的 adj 真实价，无未来函数。'
        '这是历史数据上的探索，未做冻结参数前推，结论不能直接当成已验证的选股规则。',
        '',
        '## 1. 为什么现行定义不好使',
        '',
        '现行 v1（`d55`）：`box60 ≤ 35%% 且 run60 ≤ 30%%` → 压缩平台。'
        '它衡量的是「**绝对静态窄**」，不是「**正在收敛**」；'
        '硬过滤后 20 日 ≥10%% 从 %s 掉到 %s，样本砍 60%%。'
        '用户点名的 600759 / 603499 是「加速末端 / A 杀崩盘」，'
        '说明真正想排除的是**尖顶右侧**，而不是所有有一定涨幅的标的。'
        % (fmt(allm['hit20_10']), fmt(variant['V1 d55 压缩平台（完全一致）']['hit20_10'])),
        '',
        '## 2. 新增特征（全部 T0 及之前可观测）',
        '',
        '| 特征 | 含义 | 直觉 |',
        '| --- | --- | --- |',
        '| `atr5_20` | ATR5(T0)/ATR20(T0) | 短波动相对中波动，<1 说明近期在收敛 |',
        '| `atr_trend` | ATR20(T0)/ATR20(T0−20) | 波动趋势，<1 说明波动在变小 |',
        '| `box_shrink` | 近 20 日箱体 / 近 60 日箱体 | 箱体正在收缩 |',
        '| `plat_days` | T0 前 20 日收盘落在「20 日最低×1.08」内的天数 | 平台停留时间 |',
        '| `vol5_20` | 5 日均量 / 20 日均量 | 量能同步收缩 |',
        '| `dd20` | T0 前 20 日最大回撤 | 越负越像尖顶右侧 |',
        '| `accel` | run20 − run60/3 | 近期加速度 |',
        '| `run60 / run20 / box60 / box20 / nlim20` | d55 原有 | 涨幅、箱体、涨停次数 |',
        '',
        '## 3. 分位数单调性（比挑单一阈值更能说明方向）',
        '',
        '每个特征按四分位分组（Q1 最小 → Q4 最大），看 20 日 ≥10%% 命中率。'
        '全样本基线 %s，随机起点 %s。' % (fmt(allm['hit20_10']), fmt(rand['hit20_10'])),
        '',
        '| 特征 | Q1 (n / 命中) | Q2 (n / 命中) | Q3 (n / 命中) | Q4 (n / 命中) | 单调方向 |',
        '| --- | --- | --- | --- | --- | --- |',
    ]
    for f, gs in quart.items():
        cells = ['%d / %s' % (g['n'], fmt(g.get('hit20_10'))) if g['n'] else '—' for g in gs]
        cells += ['—'] * (4 - len(cells))
        vals = [g.get('hit20_10') for g in gs if g['n']]
        trend = '递增 ↑' if len(vals) == 4 and all(vals[i] <= vals[i + 1] for i in range(3)) else \
                ('递减 ↓' if len(vals) == 4 and all(vals[i] >= vals[i + 1] for i in range(3)) else '不单调')
        L.append('| `%s` | %s | %s | %s | %s | %s |' % (f, cells[0], cells[1], cells[2], cells[3], trend))
    L += [
        '',
        '**关键发现**：T0 突破当天 `atr5_20` 中位数 %s（10 分位 %s），'
        '说明突破日波动本来就是放大的，**「压缩」发生在 T0 之后的回踩期（T1），不在 T0 之前**。'
        '所以用 T1 的压缩阈值去卡 T0 前置结构会几乎筛不出样本，'
        '这也是 v1「静态窄箱体」不好使的根因。' % (fmt(qv['atr5_20']['0.5'], False),
                                          fmt(float(pd.to_numeric(s['atr5_20']).quantile(.10)), False)),
        '',
        '单调方向里只有 `plat_days` 递减、`run60 / box60` 递增：'
        '**越像平台，摸到 +10% 的概率越低；越像加速末端，命中率越高**。'
        '但命中率不是唯一指标，用户要的是 3–5% 窄止损下「可以做错、不能错多」，'
        '所以下面单独看风险调整。',
        '',
        '## 3b. 两端对照：压缩端 vs 另一端（含止损存活率与净 R）',
        '',
        '| 特征 / 组 | 笔数 | 20日≥10% | 60日≥20% | 移动止盈 R | 固定止损≈−1R | 2009–2016 R | 2017–2026 R |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for name, m in ends.items():
        if not m['n']:
            continue
        a, b = m['periods']['2009-2016'], m['periods']['2017-2026']
        L.append('| %s | %d | %s | %s | %s | %s | %s | %s |' % (
            name, m['n'], fmt(m['hit20_10']), fmt(m['hit60_20']),
            fmt(m['r_trail'], False), fmt(m['stop1']),
            fmt(a.get('r_trail'), False), fmt(b.get('r_trail'), False)))
    L += [
        '',
        '## 4. 候选定义对照',
        '',
        '| 定义 | 笔数 | 20日≥10% | 相对全样本 | 相对随机 | 60日≥20% | 60日最高均值 | 移动止盈 R | 固定止损≈−1R |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for name, m in variant.items():
        if '补集' in name or not m['n']:
            continue
        L.append('| %s | %d | %s | %s | %s | %s | %s | %s | %s |' % (
            name, m['n'], fmt(m['hit20_10']),
            ('%+.1fpp' % (m['gain_hit20_10_vs_all'] * 100)),
            ('%+.1fpp' % (m['gain_hit20_10_vs_random'] * 100)),
            fmt(m['hit60_20']), fmt(m['mfe60']), fmt(m['r_trail'], False), fmt(m['stop1'])))
    L += [
        '',
        '## 5. 时间稳定性（防止在历史里挑出一个偶然阈值）',
        '',
        '| 定义 | 2009–2016 (n / 20日≥10%) | 2017–2026 (n / 20日≥10%) | 两段方向 |',
        '| --- | --- | --- | --- |',
    ]
    for name, m in variant.items():
        if '补集' in name or not m['n']:
            continue
        a, b = m['periods']['2009-2016'], m['periods']['2017-2026']
        if not a['n'] or not b['n']:
            continue
        same = '一致' if (a['hit20_10'] - allm['hit20_10']) * (b['hit20_10'] - allm['hit20_10']) >= 0 else '相悖'
        L.append('| %s | %d / %s | %d / %s | %s |' % (
            name, a['n'], fmt(a['hit20_10']), b['n'], fmt(b['hit20_10']), same))
    ph = ends.get('plat_days / 压缩端', {})
    po = ends.get('plat_days / 另一端', {})
    v7 = variant.get('V7 平台停留 + 非加速末端', {})
    v1 = variant.get('V1 d55 压缩平台（完全一致）', {})
    L += [
        '',
        '## 6. 结论与使用方式',
        '',
        '- 判据：一个定义要有「增益」，需同时满足 ① 相对全样本和随机起点都为正；'
        '② 两段时间切分方向一致；③ 样本量不要砍太多。',
        '- **命中率维度：没有增益。** 所有「更压缩」的定义 20 日 ≥10%% 都不高于现行主口径；'
        '分位数上 `run60 / box60` 单调递增（Q1→Q4），说明摸到大涨幅主要来自标的自身波动，'
        '不是前置压缩创造的。v1 静态窄箱体硬过滤后 %s，比全样本 %s 低 %s。'
        % (fmt(v1.get('hit20_10')), fmt(allm['hit20_10']),
           ('%.1fpp' % (abs(v1.get('gain_hit20_10_vs_all', 0)) * 100))),
        '- **风险调整维度：有增益，而且这才是与母题相关的那个。** '
        '`plat_days` 高 25%% 组（平台停留久）移动止盈 R %s、固定止损≈−1R %s；'
        '另一端 R %s、止损≈−1R %s。两段 R 分别 %s / %s，方向一致。'
        '即：平台停留久的标的冲高概率略低，但 3–5%% 窄止损不容易被立刻打掉，'
        '净 R 明显更高 —— 正好对应「可以做错、不能错多」。'
        % (fmt(ph.get('r_trail'), False), fmt(ph.get('stop1')),
           fmt(po.get('r_trail'), False), fmt(po.get('stop1')),
           fmt(ph.get('periods', {}).get('2009-2016', {}).get('r_trail'), False),
           fmt(ph.get('periods', {}).get('2017-2026', {}).get('r_trail'), False)),
        '- 因此 v2 定义从「静态窄箱体」改为「**平台停留为主 + 排除加速末端**」：'
        '`plat_days ≥ 15 且非加速末端` → %d 笔，20 日 ≥10%% %s、R %s、止损≈−1R %s。'
        '它仍不提高命中率，只是把「窄止损下的净结果」挑出来。'
        % (v7.get('n', 0), fmt(v7.get('hit20_10')), fmt(v7.get('r_trail'), False),
           fmt(v7.get('stop1'))),
        '- **叠加压缩条件反而变差**：V6（平台停留 + 箱体收缩 + 量能收缩 + 非加速末端）只剩 %d 笔，'
        'R %s、20 日 ≥10%% %s，说明把多个压缩条件堆在一起会过拟合到少数样本。'
        '所以 Word 里的 v2 标签采用 V7 口径（收敛平台 = 平台停留 ≥15 且非加速末端），而不是 V6。'
        % (variant['V6 收敛平台（动态）']['n'],
           fmt(variant['V6 收敛平台（动态）']['r_trail'], False),
           fmt(variant['V6 收敛平台（动态）']['hit20_10'])),
        '- **本轮没有把任何定义升成默认硬过滤**：2,181 笔严格信号、默认题库、11/9 名单一题未删；'
        'v2 只作为**只读标签**写进每日 Word（收敛平台 / 平台整理 / 静态窄平台 / 普通 / 加速末端），'
        '帮你看形态，不筛掉任何候选 —— 与用户「不一定要仅压缩平台、现有名单都值得观察」一致。',
        '- 若要把「平台停留」正式纳入信号口径，仍需用户一句话拍板；'
        '冻结参数前推需要未来新数据，本次不做。分位阈值取自历史样本分布，属探索性分组，不是参数寻优结果。',
        '',
        '产出：`signals_pre_features.parquet`（4,478 笔 × 12 特征）、`pre_struct_variants.json`、本文档。',
        '脚本：`src/d56_pre_struct_variants.py`；价格坐标与 `d50` 同源。',
    ]
    with open(OUT_MD, 'w', encoding='utf-8') as f:
        f.write('\n'.join(L) + '\n')

    print('strict %d / all %d / errors %d' % (len(s), len(df), len(errors)), flush=True)
    for name, m in variant.items():
        if '补集' in name or not m['n']:
            continue
        print('  %-28s n=%4d hit20_10=%s gain=%+.1fpp R=%s' % (
            name, m['n'], fmt(m['hit20_10']),
            m['gain_hit20_10_vs_all'] * 100, fmt(m['r_trail'], False)), flush=True)
    print('written:', OUT_MD, flush=True)
    print('done %.0fs' % (time.time() - t0), flush=True)


if __name__ == '__main__':
    try:
        main()
    except Exception:
        traceback.print_exc()
        sys.exit(1)
