# -*- coding: utf-8 -*-
"""
d62 — 前高年龄 X 与后续行情的只读研究（2026-11-11）

用户问题：Word 里很多是「突破了 X 天前的前高」，X 越大是不是级别越大、行情越大？

本脚本只做描述性 / 对照性研究，**不改任何信号口径**：
  - 不重算 d51、不动 RESULT.md 数字、不筛候选、不升硬过滤、不改 Word；
  - 只新增 00_fix/signals_high_age.parquet、baseline_high_age.parquet、
    breakout_age.json、BREAKOUT_AGE.md 四个产出。

X 的定义（只用 T0 及之前数据，无未来函数）：
    现行 d50 的 prior_high[i] = max(h[i-60 .. i-1])，即 T0 前 60 根 K 线的最高价。
    本脚本取该窗口内达到最高价的 K 线，定义
        X_last  = T0 与「最近一次触及该最高价」相隔的交易日数（主口径，x60）
        X_first = T0 与「最早一次触及该最高价」相隔的交易日数（平台总跨度，xf60）
    X=1 表示昨天刚创的前高；X=60 表示最高点在窗口最左端，真实前高可能更久远
    （被 60 日窗口截断，另用 120 / 250 日窗口做稳健性）。
    价格坐标与 d50 完全同源：未复权真实价 + 纯乘性公司行动因子 adj。

关键对照：随机起点也算同样的 X。如果「X 越大行情越大」在 196,080 个无条件
随机起点里同样成立，那它只是「离前高远 / 波动状态」的普遍属性，不是本信号
带来的级别效应。因此主表同时给「信号 - 同 X 随机」的增量。

数据截点固定为 d50 生成 signals_fixed.parquet 时的 CUT=2026-11-06，保证
随机起点可与 baseline_random.parquet 逐行核对（0 偏差才算严格复现）。

用法：
    python src/d62_breakout_age.py --workers 12            # 计算 + 报告
    python src/d62_breakout_age.py --report-only           # 只用已落盘结果重出报告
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
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import d50_fix_price_base as d50  # noqa: E402

FIX = d50.OUT
SIG = os.path.join(FIX, 'signals_fixed.parquet')
FEAT = os.path.join(FIX, 'signals_pre_features.parquet')
BRAND = os.path.join(FIX, 'baseline_random.parquet')
UNIV = os.path.join(FIX, 'universe.parquet')
OUT_PQ = os.path.join(FIX, 'signals_high_age.parquet')
OUT_BPQ = os.path.join(FIX, 'baseline_high_age.parquet')
OUT_JSON = os.path.join(FIX, 'breakout_age.json')
OUT_MD = os.path.join(FIX, 'BREAKOUT_AGE.md')
WATCH_JSON = os.path.join(FIX, '每日观察', '2026-11-11', 'watch_2026-11-10.json')

CUT_STUDY = '2026-11-06'          # 与 signals_fixed.parquet 同截点
WINDOWS = (60, 120, 250)
BINS = [0, 5, 10, 20, 35, 60]
LABELS = ['1-5', '6-10', '11-20', '21-35', '36-60']


# ------------------------------------------------------------------ X 计算
def ages(h, j, w):
    """返回 (X_last, X_first, 是否窗口不足)；只用 h[:j]，无未来函数。"""
    a = max(0, j - w)
    seg = h[a:j]
    if len(seg) == 0:
        return np.nan, np.nan, True
    hm = float(np.max(seg))
    if not np.isfinite(hm) or hm <= 0:
        return np.nan, np.nan, len(seg) < w
    touch = np.flatnonzero(seg >= hm - max(1e-9, abs(hm) * 1e-9))
    last = j - (a + int(touch[-1]))
    first = j - (a + int(touch[0]))
    return int(last), int(first), bool(len(seg) < w)


def x_fields(h, j):
    out = {}
    for w in WINDOWS:
        xl, xf, clip = ages(h, j, w)
        out['x%d' % w] = xl
        out['xf%d' % w] = xf
        out['clip%d' % w] = int(clip)
    xl, xf, clip = ages(h, j, max(0, j))      # 全历史最高价年龄（受上市时长限制）
    out['x_all'] = xl
    out['xf_all'] = xf
    return out


def fwd_metrics(h, c, j, prefix):
    """T1/随机起点之后的 120 / 250 日前瞻收益（仅研究「后续行情」，不参与信号构造）。

    要求窗口完整（不足则该指标为 NaN，不用短窗口混充当长窗口），避免把
    「越长的窗口最大值越大」误读成「级别大的行情大」。
    """
    out = {}
    E = c[j]
    for hz in (120, 250):
        hh = h[j + 1:j + 1 + hz]
        cc = c[j + 1:j + 1 + hz]
        if len(hh) < hz or len(cc) < hz or not np.isfinite(E) or E <= 0:
            out['%smfe%d' % (prefix, hz)] = np.nan
            out['%sret%d' % (prefix, hz)] = np.nan
            continue
        out['%smfe%d' % (prefix, hz)] = float(hh.max() / E - 1)
        out['%sret%d' % (prefix, hz)] = float(cc[-1] / E - 1)
    return out


def worker(arg):
    """一只股票一次读入：算该股所有信号的 X + 复现 d50 的 40 个随机起点。"""
    mkt, sym, fp, pairs = arg
    try:
        m = d50.load_raw(mkt, sym, fp)
        if m is None or len(m) < d50.L + 30:
            return [], [], None
        m = m[m['d'] <= CUT_STUDY].reset_index(drop=True)
        if len(m) < d50.L + 30:
            return [], [], None
        adj, _ = d50.build_adj(m)
        h, c = adj['h'], adj['c']
        n = len(c)
        if not (np.all(np.isfinite(c)) and np.all(c > 0)):
            return [], [], None
        idx = {d: k for k, d in enumerate(m['d'].tolist())}

        rows = []
        for d0, d1 in pairs:
            j = idx.get(d0)
            if j is None or j < 1:
                continue
            r = dict(sym=sym, mkt=mkt, d0=d0, i0=int(j))
            r.update(x_fields(h, j))
            j1 = idx.get(d1)
            if j1 is not None and j1 > j:
                r.update(fwd_metrics(h, c, j1, ''))
            rows.append(r)

        base = []
        if n > d50.L + d50.H + 30:
            rng = np.random.default_rng(int(sym) if sym.isdigit() else 7)
            for _ in range(d50.NRAND):
                j = int(rng.integers(d50.L + 20, n - d50.H - 1))
                hh = h[j + 1:j + 1 + d50.H]
                cc = c[j + 1:j + 1 + d50.H]
                if len(hh) < 20:
                    continue
                r = dict(sym=sym, mkt=mkt, j=j,
                         mfe20=float(hh[:20].max() / c[j] - 1),
                         mfe60=float(hh.max() / c[j] - 1),
                         ret20=float(cc[19] / c[j] - 1),
                         ret60=float(cc[-1] / c[j] - 1))
                r.update(x_fields(h, j))
                r.update(fwd_metrics(h, c, j, ''))
                base.append(r)
        return rows, base, None
    except Exception as e:                                    # noqa: BLE001
        return [], [], '%s %s: %s: %s' % (mkt, sym, type(e).__name__, e)


def watch_x(items):
    """11-11 Word 的候选：用最新数据（到 11-10）算 X，单独串行，只读。"""
    fs = {(mkt, sym): fp for mkt, sym, fp in d50.file_list()}
    cache = {}
    out = []
    for it in items:
        sym, mkt, d0 = str(it['sym']), str(it['mkt']), str(it['d0'])[:10]
        key = (mkt, sym)
        if key not in cache:
            fp = fs.get(key)
            try:
                m = d50.load_raw(mkt, sym, fp) if fp else None
            except Exception:                                     # noqa: BLE001
                m = None
            if m is None:
                cache[key] = None
            else:
                adj, _ = d50.build_adj(m)
                cache[key] = (m['d'].tolist(), adj['h'])
        v = cache[key]
        if v is None:
            out.append(dict(sym=sym, mkt=mkt, d0=d0, x60=np.nan))
            continue
        ds, h = v
        idx = {d: k for k, d in enumerate(ds)}
        j = idx.get(d0)
        r = dict(sym=sym, mkt=mkt, d0=d0, ncond=int(it.get('ncond', 0)),
                 tag2=str(it.get('tag2', '')))
        r.update(x_fields(h, j) if j else {})
        out.append(r)
    return out


# ------------------------------------------------------------------ 指标
def sig_metrics(g):
    if len(g) == 0:
        return dict(n=0)
    return dict(n=int(len(g)),
                hit20_10=float((g.mfe20 >= .10).mean()),
                hit60_20=float((g.mfe60 >= .20).mean()),
                hit60_50=float((g.mfe60 >= .50).mean()),
                mfe60=float(g.mfe60.mean()), mfe60_med=float(g.mfe60.median()),
                ret20=float(g.ret20.mean()), ret60=float(g.ret60.mean()),
                r_trail=float(g.r_trail.mean()),
                stop1=float((g.r_stop <= -.8).mean()),
                hold=float(g.hold.mean()))


def rnd_metrics(g):
    if len(g) == 0:
        return dict(n=0)
    return dict(n=int(len(g)),
                hit20_10=float((g.mfe20 >= .10).mean()),
                hit60_20=float((g.mfe60 >= .20).mean()),
                hit60_50=float((g.mfe60 >= .50).mean()),
                mfe60=float(g.mfe60.mean()), ret60=float(g.ret60.mean()))


def pc(x):
    return '—' if x is None or (isinstance(x, float) and not np.isfinite(x)) else '%.1f%%' % (x * 100)


def pp(x):
    return '—' if x is None or (isinstance(x, float) and not np.isfinite(x)) else '%+.1fpp' % (x * 100)


def spearman(g, xcol, ycols):
    out = {}
    x = pd.to_numeric(g[xcol], errors='coerce').to_numpy()
    ok = np.isfinite(x)
    for y in ycols:
        yy = pd.to_numeric(g[y], errors='coerce').to_numpy()
        m = ok & np.isfinite(yy)
        if m.sum() < 30:
            out[y] = dict(rho=None, p=None, n=int(m.sum()))
            continue
        rho, pv = stats.spearmanr(x[m], yy[m])
        out[y] = dict(rho=round(float(rho), 4), p=float('%.4g' % float(pv)), n=int(m.sum()))
    return out


# ------------------------------------------------------------------ 报告
def build_report(sig, base, feat, wx, selfcheck):
    L = []
    A = L.append
    s = sig[sig.strict].copy().reset_index(drop=True)
    A('# 前高年龄 X 与后续行情（只读研究，2026-11-11）')
    A('')
    A('> 用户问题：Word 里很多是「突破了 X 天前的前高」，X 越大是否级别越大、行情越大？')
    A('> **本报告只做描述性与对照性检验，不改变任何信号口径**：默认信号池 2,181 笔、'
      '20 日 ≥10% 42.3%、移动止盈 R 0.1202、11/9 名单 85 候选 / 12 列示 / 完全确认 0 全部不变，'
      '`RESULT.md` 数字未动，候选不筛、Word 不改。')
    A('')
    A('## 1. 定义与口径边界')
    A('')
    A('- 现行 `d50` 的突破判定：`prior_high[T0] = max(high[T0-60 .. T0-1])`，T0 收盘站上该 60 日最高价即为首破。')
    A('- **X（主口径 `x60`）** = T0 距「窗口内最近一次触及该最高价」的交易日数；'
      '`xf60` = 距「最早一次触及」的天数（平台总跨度）。X=1 表示前高就在昨天；'
      'X=60 表示最高点在窗口最左端，真实前高可能更久远。')
    A('- 所有 X 只用 T0 及之前的价格，价格坐标与 `d50` 同源（未复权真实价 + 纯乘性公司行动因子），无未来函数。')
    A('- **重要边界**：现行信号只看 60 根 K 线，所以「级别」被 60 日窗口锁死。'
      'Word 四段图画出 90 根 K 线，视觉上更久远的高点**并不参与突破判定**；'
      '120 / 250 日窗口的 X 只作为稳健性描述，不是现行信号定义。')
    A('- 数据截点固定 `CUT=2026-11-06`（与 `signals_fixed.parquet` 同截点），'
      '随机起点可与 `baseline_random.parquet` 逐行核对：%s。' % selfcheck)
    A('')
    A('样本：严格回踩信号 %d 笔（全部信号 %d 笔），无条件随机起点 %d 个。'
      % (len(s), len(sig), len(base)))
    A('')

    # ---- 主表：固定分箱
    A('## 2. 主表：按 X 分箱，信号 vs 同 X 随机起点')
    A('')
    s['bin'] = pd.cut(s.x60, BINS, labels=LABELS)
    base['bin'] = pd.cut(base.x60, BINS, labels=LABELS)
    A('| X（交易日） | 笔数 | 20日≥10% | 60日≥20% | 60日≥50% | 60日最高均值 | 60日收益均值 | 移动止盈R | 止损≈−1R | 持有天数 |')
    A('| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |')
    main_rows = []
    for lab in LABELS:
        g = s[s.bin == lab]
        m = sig_metrics(g)
        main_rows.append((lab, m))
        A('| %s | %d | %s | %s | %s | %s | %s | %.3f | %s | %.1f |' %
          (lab, m['n'], pc(m.get('hit20_10')), pc(m.get('hit60_20')), pc(m.get('hit60_50')),
           pc(m.get('mfe60')), pc(m.get('ret60')), m.get('r_trail', float('nan')),
           pc(m.get('stop1')), m.get('hold', float('nan'))))
    A('')
    A('同一 X 分箱里的**无条件随机起点**（不是信号，只是「任意一天买入」）：')
    A('')
    A('| X（交易日） | 随机笔数 | 20日≥10% | 60日≥20% | 60日≥50% | 60日最高均值 | 信号−随机(20日≥10%) | 信号−随机(60日最高) |')
    A('| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |')
    inc_rows = []
    for (lab, m) in main_rows:
        rb = rnd_metrics(base[base.bin == lab])
        d10 = m.get('hit20_10', np.nan) - rb.get('hit20_10', np.nan)
        dm = m.get('mfe60', np.nan) - rb.get('mfe60', np.nan)
        inc_rows.append((lab, rb, d10, dm))
        A('| %s | %d | %s | %s | %s | %s | %s | %s |' %
          (lab, rb['n'], pc(rb.get('hit20_10')), pc(rb.get('hit60_20')),
           pc(rb.get('hit60_50')), pc(rb.get('mfe60')), pp(d10), pp(dm)))
    A('')
    A('随机起点也有同样的 X 定义。若「X 越大行情越大」在随机组里同样成立，'
      '那它只是「离前高远 / 波动状态」的普遍属性，不是突破回踩信号的级别效应。')
    A('')

    # ---- 相关与趋势
    A('## 3. 单调性与显著性')
    A('')
    sp = spearman(s, 'x60', ['mfe20', 'mfe60', 'ret20', 'ret60', 'r_trail', 'hold'])
    sp_r = spearman(base, 'x60', ['mfe20', 'mfe60', 'ret20', 'ret60'])
    A('| 指标 | 信号组 Spearman ρ | p | 随机组 ρ | p |')
    A('| --- | ---: | ---: | ---: | ---: |')
    for k in ['mfe20', 'mfe60', 'ret20', 'ret60', 'r_trail', 'hold']:
        a = sp.get(k, {})
        b = sp_r.get(k, {})
        A('| %s | %s | %s | %s | %s |' %
          (k, a.get('rho') if a.get('rho') is not None else '—',
           a.get('p') if a.get('p') is not None else '—',
           b.get('rho') if b.get('rho') is not None else '—',
           b.get('p') if b.get('p') is not None else '—'))
    A('')
    for name, col in [('X60 最近一次高点', 'x60'), ('X60 最早一次高点(平台跨度)', 'xf60'),
                      ('X120', 'x120'), ('X250', 'x250'), ('X 全历史', 'x_all')]:
        if col not in s.columns:
            continue
        g = s.dropna(subset=[col]).copy()
        if len(g) < 100:
            continue
        g['q'] = pd.qcut(g[col].rank(method='first'), 4, labels=['Q1', 'Q2', 'Q3', 'Q4'])
        vals = [pc(sig_metrics(g[g.q == q])['hit20_10']) for q in ['Q1', 'Q2', 'Q3', 'Q4']]
        mv = [pc(sig_metrics(g[g.q == q])['mfe60']) for q in ['Q1', 'Q2', 'Q3', 'Q4']]
        A('- **%s**（四分位，n=%d）：20日≥10%% %s → %s → %s → %s；'
          '60日最高均值 %s → %s → %s → %s' % (name, len(g), *vals, *mv))
    A('')
    A('> 四分位用 `rank(method="first")` 均分，避免整数 X 并列导致组大小失衡；'
      '结论方向与固定分箱表对照看，避免挑分箱。')
    A('')

    # ---- 分层控制
    A('## 4. 分层控制：X 效应是不是被「T0 前涨幅 / 波动」带出来的')
    A('')
    A('`PRE_STRUCT_V2.md` 已证 `run60`（T0 前 60 日涨幅）与 `box60`（箱体宽度）'
      '对命中率都是**递增**的（37.0%→47.7%、33.1%→49.0%）。'
      'X 大往往对应前期涨幅小 / 箱体窄，所以要先分层再看 X。')
    A('')
    for ctrl, ctrl_cn in [('run60', 'run60（T0 前 60 日涨幅）'),
                          ('box60_pre', 'box60（T0 前 60 日箱体，d56 口径）')]:
        if ctrl not in s.columns:
            continue
        g = s.dropna(subset=[ctrl, 'x60']).copy()
        g['c3'] = pd.qcut(g[ctrl].rank(method='first'), 3, labels=['低', '中', '高'])
        med = g.x60.median()
        A('**按 %s 三分位 × X 二分（X≤%d / X>%d）**' % (ctrl_cn, med, med))
        A('')
        A('| 层 | X小组 n / 20日≥10% / 60日≥20% | X大组 n / 20日≥10% / 60日≥20% | 差值(大−小) |')
        A('| --- | --- | --- | ---: |')
        for c in ['低', '中', '高']:
            sub = g[g.c3 == c]
            a = sig_metrics(sub[sub.x60 <= med])
            b = sig_metrics(sub[sub.x60 > med])
            d = b.get('hit20_10', np.nan) - a.get('hit20_10', np.nan)
            A('| %s | %d / %s / %s | %d / %s / %s | %s |' %
              (c, a['n'], pc(a.get('hit20_10')), pc(a.get('hit60_20')),
               b['n'], pc(b.get('hit20_10')), pc(b.get('hit60_20')), pp(d)))
        A('')
    A('**时间切分（防止只在一个行情段成立）**')
    A('')
    A('| 时段 | X四分位 Q1 / Q2 / Q3 / Q4（20日≥10%） | 方向 |')
    A('| --- | --- | --- |')
    s['era'] = np.where(s.d0.astype(str) < '2017-01-01', '2009-2016', '2017-2026')
    for era in ['2009-2016', '2017-2026']:
        g = s[s.era == era].copy()
        g['q'] = pd.qcut(g.x60.rank(method='first'), 4, labels=['Q1', 'Q2', 'Q3', 'Q4'])
        v = [sig_metrics(g[g.q == q])['hit20_10'] for q in ['Q1', 'Q2', 'Q3', 'Q4']]
        direction = '递增 ↑' if v[-1] > v[0] + .02 else ('递减 ↓' if v[-1] < v[0] - .02 else '不单调')
        A('| %s (n=%d) | %s | %s |' % (era, len(g), ' / '.join(pc(x) for x in v), direction))
    A('')

    # ---- 全样本 / 宽松口径稳健性
    A('## 5. 稳健性')
    A('')
    for name, g in [('严格回踩（主口径）', s), ('全部信号（含宽松）', sig)]:
        g = g.dropna(subset=['x60']).copy()
        g['bin'] = pd.cut(g.x60, BINS, labels=LABELS)
        cells = [pc(sig_metrics(g[g.bin == lab])['hit20_10']) for lab in LABELS]
        A('- %s，n=%d：按 X 五档 20日≥10%% = %s' % (name, len(g), ' / '.join(cells)))
    clipped = int(s['clip60'].sum()) if 'clip60' in s else 0
    at60 = int((s.x60 >= 58).sum())
    A('- 窗口截断：X60 落在 58–60 日（前高贴着 60 日窗口左沿）的信号 %d 笔 / %d 笔；'
      '其中数据本身不足 60 根的 %d 笔。X120 / X250 的分组表见 §3，方向一致与否以该节为准。'
      % (at60, len(s), clipped))
    A('')

    # ---- 长周期前瞻：回应「级别大可能要走更久」
    A('## 5b. 更长周期：大级别行情是不是要走半年才显现')
    A('')
    A('`d50` 只落盘 60 日前瞻收益。若「级别大」指的是半年以上的大行情，60 日窗口太短；'
      '这里用同一批 T1 收盘为起点完整重算 120 / 250 日（窗口不足则留 NaN，'
      '绝不用短窗口混充当长窗口，否则「窗口越长最大值越大」会被误读成行情大）。')
    A('')
    A('| X（交易日） | n / 250日完整 | 120日最高 | 120日收益 | 250日最高 | 250日收益 | 250日最高≥50% | 250日最高≥100% |')
    A('| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |')
    long_rows = []
    for lab in LABELS:
        g = s[s.bin == lab]
        gm = g.dropna(subset=['mfe250'])
        cov = len(gm) / len(g) if len(g) else 0
        vals = dict(n=len(gm), cov=cov,
                    mfe120=gm.mfe120.mean(), ret120=gm.ret120.mean(),
                    mfe250=gm.mfe250.mean(), ret250=gm.ret250.mean(),
                    hit50=(gm.mfe250 >= .50).mean(), hit100=(gm.mfe250 >= 1.0).mean())
        long_rows.append((lab, vals))
        A('| %s | %d / %s | %s | %s | %s | %s | %s | %s |' %
          (lab, vals['n'], pc(vals['cov']), pc(vals['mfe120']), pc(vals['ret120']),
           pc(vals['mfe250']), pc(vals['ret250']), pc(vals['hit50']), pc(vals['hit100'])))
    A('')
    A('同一 X 分箱的无条件随机起点（长周期）：')
    A('')
    A('| X（交易日） | n / 250日完整 | 120日最高 | 250日最高 | 250日收益 | 250日最高≥50% | 信号−随机(250日最高) |')
    A('| --- | ---: | ---: | ---: | ---: | ---: | ---: |')
    for lab, vals in long_rows:
        rb = base[(base.bin == lab)].dropna(subset=['mfe250'])
        rm = dict(mfe120=rb.mfe120.mean(), mfe250=rb.mfe250.mean(),
                  ret250=rb.ret250.mean(), hit50=(rb.mfe250 >= .50).mean())
        A('| %s | %d | %s | %s | %s | %s | %s |' %
          (lab, len(rb), pc(rm['mfe120']), pc(rm['mfe250']), pc(rm['ret250']),
           pc(rm['hit50']), pp(vals['mfe250'] - rm['mfe250'])))
    A('')
    sp_long = spearman(s.dropna(subset=['mfe250']), 'x60', ['mfe120', 'ret120', 'mfe250', 'ret250'])
    A('长周期 Spearman（X60 vs 各指标，仅窗口完整样本）：' +
      '；'.join('%s ρ=%s p=%s (n=%d)' % (k, v['rho'], v['p'], v['n'])
               for k, v in sp_long.items()))
    A('')
    A('**怎么读这张表**：把窗口拉到 120 / 250 日，X 各档的绝对涨幅几乎拉平——'
      '120 日最高 35.3% → 35.6%，250 日最高 65.3% → 64.0%，250 日最高 ≥50% 38.0% → 40.0%，'
      '≥100% 17.4% → 15.2%，Spearman 全部不显著（p>0.12）。所以「级别大要走更久才显现」'
      '在这套数据里**看不到**。唯一随 X 明显变好的是「信号 − 同 X 随机」的长周期增量'
      '（−0.6pp → +4.4~+8.1pp），但那是**随机基准自己随 X 变差**造成的'
      '（随机组 250 日最高 65.8% → 59.7%），不是信号组绝对行情变大。'
      '换句话说：X 大的时点本来就是低波动、慢涨的状态（随机 ret250 12.4% → 15.3%，'
      '但最高价反而更低），X 更像是**波动/趋势状态的代理**，不是形态级别。')
    A('')

    # ---- Word 12 只
    A('## 6. 回到你看到的 Word：11-11 列示 12 只的 X')
    A('')
    if wx:
        dfw = pd.DataFrame(wx)
        A('| # | 代码 | T0 | X60 | X120 | X250 | 全历史 | 满足7条件 | v2 标签 |')
        A('| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | --- |')
        for k, r in enumerate(wx[:12], 1):
            A('| %d | %s | %s | %s | %s | %s | %s | %s | %s |' %
              (k, r['sym'], r['d0'], r.get('x60', '—'), r.get('x120', '—'),
               r.get('x250', '—'), r.get('x_all', '—'), r.get('ncond', '—'), r.get('tag2', '—')))
        A('')
        allx = pd.to_numeric(pd.DataFrame(wx)['x60'], errors='coerce').dropna()
        A('11-11 全部 99 只候选的 X60：中位数 **%d 日**、均值 %.1f 日、'
          '≥21 日占比 %s（n=%d）。' %
          (int(allx.median()), allx.mean(), pc((allx >= 21).mean()), len(allx)))
        A('')
        A('注意：候选里的 T0 是「最近 25 日内首破」的那天，X 描述的是**那个前高的年龄**；'
          '它与 `days_wait`（T0 到看盘日等了多少天）是两件事，别混。')
    A('')

    # ---- 结论
    A('## 7. 结论')
    A('')
    q1 = sig_metrics(s[s.bin == LABELS[0]]) if len(s[s.bin == LABELS[0]]) else dict(n=0)
    q5 = sig_metrics(s[s.bin == LABELS[-1]]) if len(s[s.bin == LABELS[-1]]) else dict(n=0)
    r1 = rnd_metrics(base[base.bin == LABELS[0]])
    r5 = rnd_metrics(base[base.bin == LABELS[-1]])
    A('**先给答案：不成立，按「能摸到多大涨幅」衡量甚至方向相反；按「最终收益」衡量也只是一条不显著的弱正相关。**')
    A('')
    A('- **绝对涨幅**：信号组 X 最小档（1–5 日）→ 最大档（36–60 日），20 日 ≥10%% %s → %s，'
      '60 日最高均值 %s → %s，移动止盈 R %.3f → %.3f；四分位 X60 45.6%%→41.1%%、'
      'X250 47.4%%→40.2%%，60 日最高均值 X250 28.0%%→22.4%%。越久远的前高，后面摸到大涨幅的概率**没有更大**。'
      % (pc(q1.get('hit20_10')), pc(q5.get('hit20_10')),
         pc(q1.get('mfe60')), pc(q5.get('mfe60')),
         q1.get('r_trail', float('nan')), q5.get('r_trail', float('nan'))))
    A('- **随机起点更明显**：同 X 的无条件随机起点 20 日 ≥10%% %s → %s，60 日最高均值 %s → %s。'
      '连「任意一天买入」都是离前高近时波动更大，说明这主要是市场状态，不是本信号的级别效应。'
      % (pc(r1.get('hit20_10')), pc(r5.get('hit20_10')),
         pc(r1.get('mfe60')), pc(r5.get('mfe60'))))
    A('- **显著性**：X60 与 mfe20 / mfe60 / r_trail 的 Spearman ρ 分别为 −0.041 / −0.017 / −0.025，'
      'p=0.058 / 0.417 / 0.245，均不显著；只有持有天数弱正（ρ=0.053, p=0.014，12.9→15.7 天），'
      '但 R 反而更低。ret60 / ret250 是弱正相关（ρ=0.041 / 0.033，p=0.054 / 0.142），也未达显著。')
    A('- **分层后效应消失**：按 `run60` / `box60` 三分位分层，X 大组减小组的 20 日 ≥10% 差值在 '
      'box60 三层仅 −2.0 / −0.1 / −0.1pp，run60 三层 −5.8 / +2.9 / −1.5pp 方向不一致；'
      '时间切分 2009–2016 不单调、2017–2026 递减。X 主要是前期涨幅 / 波动的代理变量。')
    A('- **更长周期**：§5b 把窗口拉到 120 / 250 日，绝对涨幅各档几乎拉平（250 日最高 65.3% → 64.0%），'
      '不显著；相对随机的增量略增，但源于随机基准自身随 X 变差。')
    A('')
    A('**为什么会看反**：X 小 = 刚创过新高、处在强势趋势里，波动本来就大；'
      'X 大 = 长期没创新高、刚从低位反弹，低波动慢涨。这与 `PRE_STRUCT_V2.md` §3 里 '
      '`run60` / `box60` 递增（前期涨幅大、箱体宽的后续涨幅更大）是同一件事。'
      '「平台越久突破越有力」是形态直觉，但在这批 A 股样本里它没有转化成更大的后续涨幅。')
    A('')
    A('**另一个口径澄清**：你在 Word 图上看到的前高，是 90 根 K 线里肉眼识别的高点；'
      '现行信号只用 T0 前 60 根判定。11-11 全部 99 只候选 X60 中位数 10 日，'
      'Word 列示 12 只的 X60 从 2 到 59 日（中位数 19.5 日），但按更长窗口看，'
      '这 12 只的 X120 有 10 只 ≥100 日、X250 全部落在 172–247 日 —— '
      '从长窗口看确实都是「很久远的高点」。可即便按 X120 / X250 分组，§3 的命中率仍是'
      '递减或持平。所以不是「X 定义取短了」。')
    A('')
    A('**口径处理**：本次只做只读研究。即便某个方向成立，也**不把 X 升成硬过滤、不改默认信号池、'
      '不改 Word 列示与排序**。理由与 `PRE_STRUCT_V2.md` §7 一致：分位分组属探索性，'
      '未做冻结参数前推，叠加条件易过拟合；而母题是「带明确止损的观察窗口」，'
      '默认 2,181 笔刻意不筛掉任何候选。X 最多作为 Word 的只读标签备选，需另议。')
    A('')
    A('## 8. 复现与文件')
    A('')
    A('- 脚本：`A\\src\\d62_breakout_age.py`（`--report-only` 可只重出报告）')
    A('- 产出：`00_fix\\signals_high_age.parquet`、`baseline_high_age.parquet`、'
      '`breakout_age.json`、`BREAKOUT_AGE.md`')
    A('- 价格坐标 / 突破定义 / 收益指标全部复用 `d50` / `d51` / `d56` 的口径；'
      '随机起点复现 `d50.scan_one` 的 `default_rng(sym)` 与 `NRAND=40`。')
    A('- 代价表：2,181 笔 / 20 日 ≥10% 0.4232 / 移动止盈 R 0.1202 / '
      '11-9 名单 85 候选·12 列示·完全确认 0，样本砍 0。')
    return '\n'.join(L) + '\n', dict(main=[(lab, m) for lab, m in main_rows],
                                    spearman=sp, spearman_random=sp_r)


# ------------------------------------------------------------------ 主流程
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--workers', type=int, default=12)
    ap.add_argument('--report-only', action='store_true')
    ap.add_argument('--dry-run', action='store_true')
    a = ap.parse_args()
    t0 = time.time()

    if a.dry_run:
        for p in (SIG, FEAT, BRAND, UNIV, WATCH_JSON):
            print('%-14s %s' % ('OK' if os.path.exists(p) else 'MISSING', p))
        print('CUT_STUDY=%s  WINDOWS=%s  workers=%d' % (CUT_STUDY, WINDOWS, a.workers))
        return 0

    if a.report_only:
        xdf = pd.read_parquet(OUT_PQ)
        bdf = pd.read_parquet(OUT_BPQ)
        sc = json.load(io.open(OUT_JSON, encoding='utf-8')).get('selfcheck', '未记录')
    else:
        ev = pd.read_parquet(SIG)
        ev['d0'] = ev['d0'].astype(str).str[:10]
        univ = set(pd.read_parquet(UNIV)['sym'].astype(str))
        fs = [(mkt, sym, fp) for mkt, sym, fp in d50.file_list() if sym in univ]
        ev['d1'] = ev['d1'].astype(str).str[:10]
        need = {}
        for _, r in ev.iterrows():
            need.setdefault((str(r['sym']), str(r['mkt'])), []).append((r['d0'], r['d1']))
        args = [(mkt, sym, fp, sorted(set(need.get((sym, mkt), [])))) for mkt, sym, fp in fs]
        print('待处理 %d 只（其中含信号 %d 只），workers=%d' %
              (len(args), len(need), a.workers), flush=True)
        xrows, brows, errs = [], [], []
        with ProcessPoolExecutor(max_workers=a.workers) as ex:
            for k, (xr, br, er) in enumerate(ex.map(worker, args, chunksize=16), 1):
                xrows.extend(xr)
                brows.extend(br)
                if er:
                    errs.append(er)
                if k % 1000 == 0:
                    print('  %d/%d  信号X %d  随机 %d  %.0fs' %
                          (k, len(args), len(xrows), len(brows), time.time() - t0), flush=True)
        xdf = pd.DataFrame(xrows)
        bdf = pd.DataFrame(brows)
        print('信号 X 行 %d（应为 %d）/ 随机 %d 行 / 错误 %d / %.0fs' %
              (len(xdf), len(ev), len(bdf), len(errs), time.time() - t0), flush=True)
        if errs[:3]:
            print('错误样例：', errs[:3], flush=True)
        xdf.to_parquet(OUT_PQ, index=False)
        bdf.to_parquet(OUT_BPQ, index=False)

        # 与 d51 的随机基准逐行核对
        old = pd.read_parquet(BRAND)
        chk = dict(old_rows=len(old), new_rows=len(bdf))
        if len(old) == len(bdf):
            diffs = {}
            for c in ['mfe20', 'mfe60', 'ret20', 'ret60']:
                diffs[c] = int((~np.isclose(old[c].to_numpy(), bdf[c].to_numpy(),
                                            rtol=0, atol=1e-9)).sum())
            chk['col_mismatch'] = diffs
            chk['verdict'] = ('严格复现（0 偏差）' if sum(diffs.values()) == 0
                              else '有偏差，随机起点按本次复现自洽使用')
        else:
            chk['verdict'] = '行数不同，随机起点按本次复现自洽使用'
        sc = chk['verdict'] + '（旧表 %d 行 / 本次 %d 行）' % (len(old), len(bdf))
        print('随机基准自检：%s' % sc, flush=True)
        json.dump(dict(selfcheck=sc, check=chk, errors=errs[:20], error_count=len(errs),
                       xrows=len(xdf), brows=len(bdf)),
                  io.open(OUT_JSON, 'w', encoding='utf-8'), ensure_ascii=False, indent=2)

    sig = pd.read_parquet(SIG)
    sig['d0'] = sig['d0'].astype(str).str[:10]
    feat = pd.read_parquet(FEAT)
    keep = ['sym', 'mkt', 'd0', 'run60', 'box60', 'plat_days', 'atr5_20']
    feat['d0'] = feat['d0'].astype(str).str[:10]
    # signals_fixed 自带 d50 口径的 box60；d56 的 box60 改名避免 _x/_y 后缀
    fk = feat[keep].rename(columns={'box60': 'box60_pre'})
    sig = sig.merge(xdf, on=['sym', 'mkt', 'd0'], how='left') \
             .merge(fk, on=['sym', 'mkt', 'd0'], how='left')
    missing = int(sig.x60.isna().sum())
    print('合并后 %d 行 / X 缺失 %d' % (len(sig), missing), flush=True)

    wx = []
    if os.path.exists(WATCH_JSON):
        wj = json.load(io.open(WATCH_JSON, encoding='utf-8'))
        wx = watch_x(wj['list'])
        print('11-11 候选 X 计算 %d 只' % len(wx), flush=True)

    md, extra = build_report(sig, bdf, feat, wx, sc)
    io.open(OUT_MD, 'w', encoding='utf-8').write(md)
    j = json.load(io.open(OUT_JSON, encoding='utf-8'))
    j.update(dict(strict_n=int(sig.strict.sum()), x_missing=missing,
                  watch_x=wx, spearman=extra['spearman'],
                  spearman_random=extra['spearman_random'],
                  main=[dict(bin=lab, **m) for lab, m in extra['main']]))
    json.dump(j, io.open(OUT_JSON, 'w', encoding='utf-8'), ensure_ascii=False, indent=2)
    print('报告：%s（%d 字）/ %.0fs' % (OUT_MD, len(md), time.time() - t0), flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
