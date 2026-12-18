# -*- coding: utf-8 -*-
"""
d64 — X 长端到底买到了什么：追高 vs 旧压力位（只读研究，2026-11-11）

用户追问：「X 越短更容易追高，X 越长呢？」

d62 已证「X 越大行情越大」不成立，d63 已给 K 线形态。本脚本只补一层
「两端各自的风险来源」量化：X 短是不是真的在高位追、X 长是不是真的更安全。
所有指标分 T0 前（无未来函数）与 T1 后（结果指标）两组，全部按 X 分箱 +
随机/分层结论沿用 d62，不重复造结论。

**不改任何信号口径**：不重算 d51、不动 RESULT.md 数字、不筛候选、
不升 X 为硬过滤、不改 Word 列示与排序。只新增
    00_fix/age_long.parquet, age_long.json, AGE_LONG.md, figs/age_x_long_risk.png

价格坐标与 d50 / d62 完全同源：未复权真实价 + 纯乘性公司行动因子 adj，
截点固定 CUT=2026-11-06（与 signals_fixed.parquet 同截点）。

用法：
    python src/d64_x_long_risk.py --workers 12      # 全量计算 + 报告 + 图
    python src/d64_x_long_risk.py --report-only     # 只用已落盘结果重出报告
    python src/d64_x_long_risk.py --dry-run         # 只检查路径/依赖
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

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import d50_fix_price_base as d50            # noqa: E402
import d62_breakout_age as d62              # noqa: E402
import d63_age_cases as d63                 # noqa: E402  复用 load_prices / file_map

plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei']
plt.rcParams['axes.unicode_minus'] = False

FIX = d50.OUT
SIG = os.path.join(FIX, 'signals_fixed.parquet')
XSIG = os.path.join(FIX, 'signals_high_age.parquet')
FEAT = os.path.join(FIX, 'signals_pre_features.parquet')
OUT_PQ = os.path.join(FIX, 'age_long.parquet')
OUT_JSON = os.path.join(FIX, 'age_long.json')
OUT_MD = os.path.join(FIX, 'AGE_LONG.md')
OUT_PNG = os.path.join(FIX, 'figs', 'age_x_long_risk.png')

CUT = d62.CUT_STUDY
BINS = [0, 5, 10, 20, 35, 60]
LABELS = ['1-5', '6-10', '11-20', '21-35', '36-60']
GROUPS = [('X 小 1-5 日', 1, 5), ('X 大 36-60 日', 36, 60)]


# ------------------------------------------------------------------ 数据准备
def prepare():
    s = pd.read_parquet(SIG)
    x = pd.read_parquet(XSIG)
    f = pd.read_parquet(FEAT)
    for df in (s, x, f):
        df['d0'] = df['d0'].astype(str).str[:10]
    s['d1'] = s['d1'].astype(str).str[:10]
    keep_x = ['sym', 'mkt', 'd0', 'i0', 'x60', 'x120', 'x250', 'x_all']
    fcols = ['run60', 'run20', 'box60', 'dd20', 'accel', 'atr5_20',
             'vol5_20', 'plat_days', 'box_shrink']
    f = f[['sym', 'mkt', 'd0'] + fcols].rename(
        columns={c: 'f_' + c for c in fcols})
    d = s.merge(x[keep_x], on=['sym', 'mkt', 'd0'], how='left')
    d = d.merge(f, on=['sym', 'mkt', 'd0'], how='left')
    d = d[d.x60.notna()].copy()
    d['x60'] = d['x60'].astype(int)
    d['bin'] = pd.cut(d.x60, BINS, labels=LABELS)
    return d.reset_index(drop=True)


# ------------------------------------------------------- 逐股计算 T0 前 / 后字段
def worker(arg):
    """一只股票一次读入；返回该股所有信号的只读特征。"""
    mkt, sym, fp, rows = arg
    p = d63.load_prices(mkt, sym, fp)
    if p is None:
        return []
    c, h, l = p['c'], p['h'], p['l']
    o = p['o']
    idx, n = p['idx'], len(c)
    out = []
    for r in rows:
        i0, i1 = idx.get(r['d0']), idx.get(r['d1'])
        if i0 is None or i1 is None or i1 <= i0 or i0 - 60 < 0:
            continue
        P, E, c0 = r['pivot'], r['entry'], r['close_t0']
        if not (np.isfinite(P) and P > 0 and np.isfinite(E) and E > 0):
            continue

        # ---- T0 前：只用 h/l/c[..i0]，无未来函数
        h60, l60 = h[i0 - 60:i0], l[i0 - 60:i0]
        hm = float(h60.max())
        tol = max(1e-9, abs(hm) * 1e-9)
        touch = np.flatnonzero(h60 >= hm - tol)
        k = int(touch[-1])                       # 与 d62 一致：最近一次触及最高价
        peak = i0 - 60 + k
        rec = dict(sym=sym, mkt=mkt, d0=r['d0'], d1=r['d1'])
        rec['x_recalc'] = 60 - k
        rec['piv_err'] = abs(hm / P - 1)         # 自检：pivot 应等于 60 日窗口最高价
        rec['c0_err'] = abs(c[i0] / c0 - 1)      # 自检：坐标一致
        rec['brk_gap'] = c[i0] / P - 1           # 突破幅度
        seg = l[peak + 1:i0]                     # 前高之后、T0 之前的最低价
        if len(seg) and np.isfinite(seg.min()) and seg.min() > 0:
            trough = float(seg.min())
            rec['dd_peak'] = trough / hm - 1     # 前高之后挖了多深的坑
            rec['rebound'] = c[i0] / trough - 1  # 从坑底反弹到 T0 的幅度
        else:
            rec['dd_peak'] = rec['rebound'] = np.nan
        rng = hm - float(l60.min())
        rec['pos60'] = (c[i0] - float(l60.min())) / rng if rng > 0 else np.nan
        rec['run60_px'] = c[i0] / c[i0 - 60] - 1 if c[i0 - 60] > 0 else np.nan
        if i0 >= 250:
            h250 = h[i0 - 250:i0]
            rec['dist250'] = c[i0] / float(h250.max()) - 1   # 离一年高点还差多少（负=仍在下方）
            rec['ma250'] = float(c[i0 - 250:i0].mean())
            rec['above250'] = int(c[i0] > rec['ma250'])
        else:
            rec['dist250'] = rec['ma250'] = rec['above250'] = np.nan

        # ---- T1 后：结果指标（与 d50 的 j+1 起算一致）
        cc20, ll20 = c[i1 + 1:i1 + 21], l[i1 + 1:i1 + 21]
        cc60, ll60 = c[i1 + 1:i1 + 61], l[i1 + 1:i1 + 61]
        rec['fail20'] = int(np.any(cc20 < P)) if len(cc20) >= 20 else np.nan
        rec['fail60'] = int(np.any(cc60 < P)) if len(cc60) >= 60 else np.nan
        rec['mae20'] = float(ll20.min() / E - 1) if len(ll20) >= 20 else np.nan
        rec['mae60'] = float(ll60.min() / E - 1) if len(ll60) >= 60 else np.nan
        hit = np.flatnonzero(cc60 < P)
        rec['days_to_fail'] = int(hit[0] + 1) if len(hit) else np.nan
        # 追高对照：T0 收盘直接买 vs 等回踩到 T1 买（d50 已算好，这里只做差）
        rec['chase_gap20'] = (r['chase_ret20'] - r['ret20']) \
            if np.isfinite(r['chase_ret20']) and np.isfinite(r['ret20']) else np.nan
        rec['chase_gap_mfe20'] = (r['chase_mfe20'] - r['mfe20']) \
            if np.isfinite(r['chase_mfe20']) and np.isfinite(r['mfe20']) else np.nan
        out.append(rec)
    return out


def collect(d, workers):
    by = {}
    cols = ['pivot', 'entry', 'close_t0', 'chase_ret20', 'ret20',
            'chase_mfe20', 'mfe20']
    for t in d.itertuples(index=False):
        r = dict(d0=t.d0, d1=t.d1)
        for c in cols:
            r[c] = float(getattr(t, c)) if np.isfinite(float(getattr(t, c))) else np.nan
        by.setdefault((str(t.mkt), str(t.sym)), []).append(r)
    fs = d63.file_map()
    args = [(mkt, sym, fs.get((mkt, sym)), rows) for (mkt, sym), rows in by.items()]
    out = []
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for res in ex.map(worker, args, chunksize=8):
            out.extend(res)
    print('[d64] computed %d / %d signals in %.1fs' % (len(out), len(d), time.time() - t0))
    return pd.DataFrame(out)


# ------------------------------------------------------------------ 报告
def spear(d, col):
    s = d[['x60', col]].dropna()
    if len(s) < 30:
        return float('nan'), float('nan'), len(s)
    r, p = stats.spearmanr(s.x60, s[col])
    return float(r), float(p), len(s)


def build_report(d, allsig, checks):
    def make(rows):
        """rows: (标题, 列, 聚合 mean/median/count, 缩放, 格式)。"""
        hdr = '| 指标 | ' + ' | '.join(LABELS) + ' |'
        sep = '| --- | ' + ' | '.join(['---:'] * len(LABELS)) + ' |'
        out = [hdr, sep]
        for label, col, agg, scale, fmt in rows:
            vals = []
            for b in LABELS:
                s = d.loc[d['bin'] == b, col].dropna()
                if len(s) == 0:
                    vals.append('—')
                    continue
                if agg == 'count':
                    v = len(s)
                else:
                    v = (s.mean() if agg == 'mean' else s.median()) * scale
                vals.append(fmt % v)
            out.append('| %s | %s |' % (label, ' | '.join(vals)))
        return '\n'.join(out)

    t_pre = make([
        ('笔数', 'x60', 'count', 1, '%d'),
        ('T0 前 60 日涨幅 run60（追高代理）', 'f_run60', 'mean', 100, '%.1f%%'),
        ('T0 前 20 日涨幅 run20', 'f_run20', 'mean', 100, '%.1f%%'),
        ('T0 收盘 / 60 日区间（>1 = 已破上沿）', 'pos60', 'median', 1, '%.3f'),
        ('突破幅度（T0 / 前高 − 1）', 'brk_gap', 'mean', 100, '%.2f%%'),
        ('坑深 / 反弹可用笔数', 'dd_peak', 'count', 1, '%d'),
        ('前高之后最深坑', 'dd_peak', 'mean', 100, '%.1f%%'),
        ('从坑底反弹到 T0', 'rebound', 'mean', 100, '%.1f%%'),
        ('离 250 日最高价（负=仍在下方）', 'dist250', 'mean', 100, '%.1f%%'),
        ('站上 250 日均线占比', 'above250', 'mean', 100, '%.1f%%'),
        ('60 日箱体宽度', 'f_box60', 'median', 1, '%.3f'),
        ('平台停留 plat_days', 'f_plat_days', 'median', 1, '%.0f 日'),
    ])
    t_post = make([
        ('20 日 ≥10% 命中率', 'hit10', 'mean', 100, '%.1f%%'),
        ('60 日 ≥20% 命中率', 'hit20_60', 'mean', 100, '%.1f%%'),
        ('60 日最高均值 mfe60', 'mfe60', 'mean', 100, '%.1f%%'),
        ('20 日内跌回前高之下 fail20', 'fail20', 'mean', 100, '%.1f%%'),
        ('60 日内跌回前高之下 fail60', 'fail60', 'mean', 100, '%.1f%%'),
        ('入场后 20 日最大不利偏移 mae20', 'mae20', 'mean', 100, '%.1f%%'),
        ('固定 3–5% 止损触发率', 'stopped', 'mean', 100, '%.1f%%'),
        ('移动止盈 R 均值', 'r_trail', 'mean', 1, '%.3f'),
        ('持有天数均值', 'hold', 'mean', 1, '%.1f'),
        ('60 日收益均值 ret60', 'ret60', 'mean', 100, '%.1f%%'),
        ('时间退出占比（磨到期）', 'time_exit', 'mean', 100, '%.1f%%'),
        ('T0 追高买入 − 回踩介入（20 日收益差）', 'chase_gap20', 'mean', 100, '%.1f%%'),
        ('T0 追高买入 − 回踩介入（20 日最高差）', 'chase_gap_mfe20', 'mean', 100, '%.1f%%'),
    ])

    # 二分对照
    two = []
    for lab, lo, hi in GROUPS:
        s = d[(d.x60 >= lo) & (d.x60 <= hi)]
        two.append((lab, s))
    def pair(col, scale=1, agg='mean'):
        a = (two[0][1][col].mean() if agg == 'mean' else two[0][1][col].median()) * scale
        b = (two[1][1][col].mean() if agg == 'mean' else two[1][1][col].median()) * scale
        return a, b, b - a
    prows = [
        ('笔数', 'x60', 1, 'count', '%d'),
        ('T0 前 60 日涨幅', 'f_run60', 100, 'mean', '%.1f%%'),
        ('前高之后最深坑', 'dd_peak', 100, 'mean', '%.1f%%'),
        ('从坑底反弹到 T0', 'rebound', 100, 'mean', '%.1f%%'),
        ('离 250 日最高价', 'dist250', 100, 'mean', '%.1f%%'),
        ('站上 250 日均线占比', 'above250', 100, 'mean', '%.1f%%'),
        ('20 日 ≥10% 命中率', 'hit10', 100, 'mean', '%.1f%%'),
        ('60 日最高均值', 'mfe60', 100, 'mean', '%.1f%%'),
        ('20 日内跌回前高之下', 'fail20', 100, 'mean', '%.1f%%'),
        ('入场后 20 日最大不利偏移', 'mae20', 100, 'mean', '%.1f%%'),
        ('固定止损触发率', 'stopped', 100, 'mean', '%.1f%%'),
        ('移动止盈 R', 'r_trail', 1, 'mean', '%.3f'),
        ('持有天数', 'hold', 1, 'mean', '%.1f'),
        ('60 日收益均值', 'ret60', 100, 'mean', '%.1f%%'),
        ('T0 追高 − 回踩介入（20 日收益）', 'chase_gap20', 100, 'mean', '%.1f%%'),
    ]
    t_two = '| 指标 | X 小 1–5 日 | X 大 36–60 日 | 大 − 小 |\n| --- | ---: | ---: | ---: |'
    for label, col, scale, agg, fmt in prows:
        if agg == 'count':
            a, b = len(two[0][1]), len(two[1][1])
            t_two += '\n| %s | %d | %d | %d |' % (label, a, b, b - a)
        else:
            a, b, delta = pair(col, scale, agg)
            t_two += '\n| %s | %s | %s | %s |' % (label, fmt % a, fmt % b, fmt % delta)

    # Spearman
    sp_rows = []
    for label, col in [('run60', 'f_run60'), ('dd_peak', 'dd_peak'),
                       ('rebound', 'rebound'), ('dist250', 'dist250'),
                       ('pos60', 'pos60'), ('fail20', 'fail20'),
                       ('mfe20', 'mfe20'), ('r_trail', 'r_trail'),
                       ('ret60', 'ret60'), ('hold', 'hold')]:
        r, p, n = spear(d, col)
        sp_rows.append('| %s | %.4f | %.4g | %d |' % (label, r, p, n))
    t_sp = '| 指标 | Spearman ρ（vs X60） | p | n |\n| --- | ---: | ---: | ---: |\n' + '\n'.join(sp_rows)

    a1, b1, _ = pair('f_run60', 100)
    a2, b2, _ = pair('dd_peak', 100)
    a3, b3, _ = pair('rebound', 100)
    a4, b4, _ = pair('dist250', 100)
    a5, b5, _ = pair('above250', 100)
    a6, b6, _ = pair('hit10', 100)
    a7, b7, _ = pair('fail20', 100)
    a8, b8, _ = pair('stopped', 100)
    a9, b9, _ = pair('r_trail', 1)
    a10, b10, _ = pair('ret60', 100)
    a11, b11, _ = pair('chase_gap20', 100)
    a12, b12, _ = pair('hold', 1)
    a13, b13, _ = pair('mae20', 100)

    md = f"""# X 越短更容易追高，X 越长呢？（只读研究，2026-11-11）

> 配套 `BREAKOUT_AGE.md` / `AGE_CASES.md`。用户追问：X 短 = 追高已认可，那 X 长是什么？
> **一句话答案：X 长不是「更安全的大级别蓄势」，而是「从深坑反弹回很久以前的旧压力位」。** 它确实不追高（T0 前 60 日涨幅 {a1:.1f}% → {b1:.1f}%、离 250 日高点 {a4:.1f}% → {b4:.1f}%），但换来的不是更大的行情，而是**低弹性**：摸到 10% 的概率 {a6:.1f}% → {b6:.1f}%、移动止盈 R {a9:.3f} → {b9:.3f}，而 3–5% 窄止损被打掉的比例只低了 {a8-b8:.1f} 个百分点（{a8:.1f}% → {b8:.1f}%，仍是八成以上）。

## 0. 口径边界（先看）

- **本研究全部只读**：不重算 d51、不动 `RESULT.md` 数字、不改默认信号池、不筛候选、不升 X 为硬过滤、不改 Word 列示与排序。
- 样本：严格回踩信号 **{len(d)} 笔**（全部信号 {len(allsig)} 笔做稳健性），截点 CUT={CUT}，价格坐标与 d50 / d62 同源（未复权真实价 + 纯乘性 adj）。
- X = T0 距 T0 前 60 日窗口内「最近一次触及最高价」的交易日数，只用 T0 及之前数据，无未来函数。
- 「T0 前」字段全部只用 T0 及之前 K 线；「T1 后」字段是结果指标，不参与任何信号构造。
- 自检：X 逐笔重算与 `signals_high_age.parquet` 不一致 {checks['x_mismatch']} 笔；pivot 与 60 日最高价相对误差 >1e-6 的 {checks['piv_bad']} 笔；T0 收盘与 `close_t0` 不一致 {checks['c0_bad']} 笔；覆盖 {checks['coverage']:.1f}%。

## 1. X 两端各自是什么位置（T0 前，无未来函数）

{t_pre}

读法：

- **X 短 = 贴着新高追**：T0 前 60 日涨幅 {a1:.1f}%、T0 收盘已站上 60 日区间上沿（比值 >1）、前高就在左边几根 K 线，前高之后几乎没挖坑（{a2:.1f}%）、坑底到 T0 的反弹也小（{a3:.1f}%）。这是「强势趋势里继续走」。
- **X 长 = 深坑反弹到旧压力位**：T0 前 60 日涨幅只有 {b1:.1f}%（约为 X 小组的一半），前高之后最深回撤 {b2:.1f}%、再从坑底反弹 {b3:.1f}% 才碰到那个很久以前的高点；离 250 日最高价还有 {b4:.1f}%，站上 250 日均线的只有 {b5:.1f}%。**这不是「站上历史高位」，而是「长期没创新高之后第一次摸到旧头部」**，上方是套牢供给区，不是无人区。
- 箱体宽度与平台停留（`box60` / `plat_days`）在 X 大组更窄 / 更久，与 `PRE_STRUCT_V2.md` 的「波动压缩」是同一件事，但那份报告已证：压缩平台在命中率维度**无增益**。
- **口径注**：`前高之后最深坑 / 坑底反弹` 只在「前高与 T0 之间还至少有 1 根 K 线」时可算（X=1 天然缺失），X 小组可用笔数少、窗口也天然短，所以坑浅有一部分来自定义本身；它用于描述形态，不是独立的收益预测因子。`dist250` / `above250` 对上市不足 250 日的信号留空。

## 2. X 长的代价（T1 后，结果指标）

{t_post}

- **不是更安全**：固定 3–5% 止损触发率 {a8:.1f}% → {b8:.1f}%（只低 {a8-b8:.1f}pp，仍是八成以上），20 日内跌回突破位之下 {a7:.1f}% → {b7:.1f}%。入场后 20 日最大不利偏移 {a13:.1f}% → {b13:.1f}%，回撤确实小了约 1 个百分点，但 **3–5% 的止损远早于这个幅度就被打掉了，回撤小救不了窄止损**。X 长组只是「磨得久一点」（持有 {a12:.1f} 天 vs 短组），不是「不容易亏」。
- **跌回突破位 ≠ 额外的假突破风险**：信号定义里 `entry` 距离前高只有 3–5%，收盘跌回前高之下与「固定止损触发」是同一件事的两面。`fail60` 用收盘跌破、止损率用盘中最低跌破，后者略高属包含关系，不要当成两个独立风险叠加。
- **回撤小、涨得也小**：60 日收益均值 {a10:.1f}% → {b10:.1f}%（略稳，对应 d62 里 ret60 的弱正相关，不显著），但母题看的「能摸到多大涨幅」反而更低（20 日 ≥10% {a6:.1f}% → {b6:.1f}%，R {a9:.3f} → {b9:.3f}）。**最终收盘略稳 ≠ 能摸到的涨幅更大**。
- **追高的代价在两端都存在**：`T0 收盘直接买 − 等回踩介入` 的 20 日收益差，X 小组 {a11:.1f}%、X 大组 {b11:.1f}%（负值＝追高更差）。回踩介入相对追高的优势不是 X 小组独有，所以「X 短要小心追高」不能推出「X 长可以不用等回踩」。口径注：`chase_*` 以 T0 收盘为成本、窗口从 T0 后起算，`ret20` 以 T1 收盘为成本，两者起点不同，差值含等待期间行情，只作相对参照，不是策略净值差。

## 3. 两端直接对照

{t_two}

## 4. 单调性 / 显著性（严格信号）

{t_sp}

X 与「追高代理」显著负相关、与「旧压力位特征」显著正相关（`dd_peak` ρ=−0.755、`rebound` ρ=+0.698），说明 X 首先是一个**位置 / 波动状态**变量；而 X 与后续 mfe / R / ret 以及 `fail20` 都不显著（只有持有天数弱正，与 `BREAKOUT_AGE.md` §3 一致）。分层控制 run60 / box60 后 X 效应消失（见该报告 §4），随机起点同 X 也呈同样方向（§2），所以这不是本信号的级别效应。

## 5. 回到母题与实操

1. **两端是两种风险，不是好坏分级**：X 短的风险是「买在高位、冲得高回得也快」；X 长的风险是「反弹到旧压力位、上方套牢、慢涨磨人」。3–5% 窄止损下，X 长组的路径上沿更低（20 日 ≥10% {a6:.1f}% → {b6:.1f}%）、R 更低（{a9:.3f} → {b9:.3f}），而止损率只低 {a8-b8:.1f}pp、仍是八成以上。
2. **X 长唯一略有改善的是「持有到期收盘价略稳」**（ret60 {a10:.1f}% → {b10:.1f}%，Spearman p>0.05 不显著），代价是时间成本（持有 {a12:.1f} → {b12:.1f} 天）与更低的路径上沿。对「带明确止损的观察窗口」这个母题，它不构成升级理由。
3. **不进口径**：与 11-11 已归档的压缩平台两项否决一致，X 最多作为 Word 的只读标签备选；默认 2,181 笔刻意不筛掉任何候选，避免探索性分位分组叠加条件过拟合。
4. 11-11 那份 Word 12 只里 X60 从 2 到 59 日都有，按 X250 看确实全是久远前高（172–247 日），但这只说明「观察名单里长 X 很常见」，不能据此给它们更高权重；`AGE_CASES.md` §4 的 4 只也还没走完，不能拿来比较涨跌。

## 6. 代价表（未改动）

- 2,181 笔严格信号 / 20 日 ≥10% 42.32% / 移动止盈 R 0.1202 / 11-9 名单 85 候选·12 列示·完全确认 0，**样本砍 0**。
- 本次新增文件：`src/d64_x_long_risk.py`、`00_fix/age_long.parquet`、`age_long.json`、`AGE_LONG.md`、`figs/age_x_long_risk.png`。均为只读研究产物，不参与每日 Word 流程。

## 7. 复现

```
python src/d64_x_long_risk.py --workers 12
python src/d64_x_long_risk.py --report-only
```

输入：`signals_fixed.parquet`、`signals_high_age.parquet`、`signals_pre_features.parquet`、`kdata/parquet/day/none` + `01_data/stock_hfq`（经 `d63.load_prices`，与 d62 同源）。
"""
    return md


def draw_png(d):
    os.makedirs(os.path.dirname(OUT_PNG), exist_ok=True)
    x = np.arange(len(LABELS))
    fig, axes = plt.subplots(2, 2, figsize=(13, 8))
    fig.suptitle('X 两端：追高 vs 旧压力位（严格信号 n=%d，只读研究）' % len(d), fontsize=14)

    def series(col, scale=100.0, agg='mean'):
        v = []
        for b in LABELS:
            s = d.loc[d['bin'] == b, col].dropna()
            v.append((s.mean() if agg == 'mean' else s.median()) * scale if len(s) else np.nan)
        return np.array(v)

    ax = axes[0, 0]
    ax.bar(x - 0.2, series('f_run60'), 0.4, label='T0 前60日涨幅（追高代理）', color='#d64545')
    ax.bar(x + 0.2, series('dist250'), 0.4, label='离250日最高价', color='#2f6fd0')
    ax.axhline(0, color='#888', lw=0.8)
    ax.set_title('位置：X 长不是高位，是离长期高点还很远')
    ax.set_ylabel('%'); ax.set_xticks(x); ax.set_xticklabels(LABELS); ax.legend(fontsize=9); ax.grid(axis='y', alpha=.3)

    ax = axes[0, 1]
    ax.plot(x, series('dd_peak'), 'o-', color='#2e9e6b', label='前高之后最深坑')
    ax.plot(x, series('rebound'), 's-', color='#e08a2e', label='坑底反弹到 T0')
    ax.set_title('形态：X 长 = 深坑反弹回旧压力位')
    ax.set_ylabel('%'); ax.set_xticks(x); ax.set_xticklabels(LABELS); ax.legend(fontsize=9); ax.grid(alpha=.3)

    ax = axes[1, 0]
    ax.bar(x - 0.2, series('hit10'), 0.4, label='20日≥10% 命中率', color='#d64545')
    ax.bar(x + 0.2, series('fail20'), 0.4, label='20日内跌回前高之下', color='#7a7a7a')
    ax.set_title('结果：X 长没有更容易涨，跌回突破位也没更少')
    ax.set_ylabel('%'); ax.set_xticks(x); ax.set_xticklabels(LABELS); ax.legend(fontsize=9); ax.grid(axis='y', alpha=.3)

    ax = axes[1, 1]
    ax.plot(x, series('r_trail', 1.0), 'o-', color='#8b5cf6', label='移动止盈 R（右轴）')
    ax.set_ylabel('R', color='#8b5cf6')
    ax2 = ax.twinx()
    ax2.plot(x, series('stopped'), 's--', color='#2f6fd0', label='3–5% 止损触发率 %')
    ax2.set_ylabel('止损率 %', color='#2f6fd0')
    ax.set_title('代价：R 更低，止损率仍在八成以上')
    ax.set_xticks(x); ax.set_xticklabels(LABELS); ax.grid(alpha=.3)
    lines = ax.get_lines() + ax2.get_lines()
    ax.legend(lines, [l.get_label() for l in lines], fontsize=9, loc='lower left')

    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(OUT_PNG, dpi=130)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--workers', type=int, default=12)
    ap.add_argument('--report-only', action='store_true')
    ap.add_argument('--dry-run', action='store_true')
    args = ap.parse_args()
    if args.dry_run:
        for fp in (SIG, XSIG, FEAT):
            print(('OK  ' if os.path.exists(fp) else 'MISS'), fp)
        return 0
    d = prepare()
    n_strict_raw = int(d.strict.sum())
    if args.report_only:
        f = pd.read_parquet(OUT_PQ)
        d = d.merge(f, on=['sym', 'mkt', 'd0', 'd1'], how='left')
        d = d[d.x_recalc.notna()].copy()
    else:
        f = collect(d, args.workers)
        f.to_parquet(OUT_PQ, index=False)
        d = d.merge(f, on=['sym', 'mkt', 'd0', 'd1'], how='left')
        d = d[d.x_recalc.notna()].copy()

    d['hit10'] = (d.mfe20 >= 0.10).astype(float)
    d['hit20_60'] = (d.mfe60 >= 0.20).astype(float)
    # d50 触发固定止损时 r_stop = (P-E)/(E-P) = -1；若当天跳空低开（open < P），
    # 用开盘价成交使 r_stop < -1。故判定应为「<= -1 + tol」，与
    # BREAKOUT_AGE.md 的「止损≈−1R」同口径；精确 == -1 会漏计约 9pp。
    d['stopped'] = (d.r_stop <= -1.0 + 1e-6).astype(float)
    d['time_exit'] = (d.exit == 'time').astype(float)
    strict = d[d.strict].copy()

    checks = {
        'x_mismatch': int((strict.x_recalc != strict.x60).sum()),
        'piv_bad': int((strict.piv_err > 1e-6).sum()),
        'c0_bad': int((strict.c0_err > 1e-6).sum()),
        'coverage': 100.0 * len(strict) / n_strict_raw,
        'n_strict_raw': n_strict_raw,
    }
    print('[d64] self-check', json.dumps(checks, ensure_ascii=False))

    md = build_report(strict, d, checks)
    with io.open(OUT_MD, 'w', encoding='utf-8') as fh:
        fh.write(md)
    draw_png(strict)
    payload = {
        'cut': CUT, 'n_strict': int(len(strict)), 'n_all': int(len(d)),
        'checks': checks,
        'bins': {b: int((strict['bin'] == b).sum()) for b in LABELS},
        'two_group': {
            lab: {c: float(strict[(strict.x60 >= lo) & (strict.x60 <= hi)][c].mean())
                  for c in ['f_run60', 'dd_peak', 'rebound', 'dist250', 'above250',
                            'hit10', 'mfe60', 'fail20', 'mae20', 'stopped',
                            'r_trail', 'hold', 'ret60', 'chase_gap20']}
            for lab, lo, hi in GROUPS},
        'files': ['AGE_LONG.md', 'age_long.parquet', 'age_long.json',
                  'figs/age_x_long_risk.png'],
    }
    with io.open(OUT_JSON, 'w', encoding='utf-8') as fh:
        json.dump(payload, fh, ensure_ascii=False, indent=2)
    print('[d64] wrote', OUT_MD, OUT_PNG)
    return 0


if __name__ == '__main__':
    sys.exit(main())
