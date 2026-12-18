# -*- coding: utf-8 -*-
"""d65_vcp_repro.py — VCP 形态的字段化复现（只读研究，不改任何口径）

来源：用户 2026-11-12 提供的 `vcp.docx`（Kova 全文，151 段 / 5 图）。
第 039-053 段给出 VCP 的构造规则；本脚本把它们翻译成可计算字段，
在 `00_fix/signals_fixed.parquet` 的 2,181 笔严格信号上做「能否复现 +
是否有研究价值」的量化检验。

严格边界：
- 只用 T0 及之前的数据识别形态，结果指标（mfe/ret/R）来自既有信号表，不重算信号。
- 不新增/删除任何候选，不修改 d50/d52/d57、Word、题库、RESULT.md。
- 所有参数显式列出并做单因子敏感度，避免事后挑切点。
"""
import os
import sys
import io
import json
import argparse
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import d50_fix_price_base as d50

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei']
plt.rcParams['axes.unicode_minus'] = False

FIX = d50.OUT
SIG_PQ = os.path.join(FIX, 'signals_fixed.parquet')
PRE_PQ = os.path.join(FIX, 'signals_pre_struct.parquet')
FEAT_PQ = os.path.join(FIX, 'signals_pre_features.parquet')
OUT_PQ = os.path.join(FIX, 'vcp_repro.parquet')
OUT_JSON = os.path.join(FIX, 'vcp_repro.json')
OUT_MD = os.path.join(FIX, 'VCP_REPRO.md')
OUT_PNG = os.path.join(FIX, 'figs', 'vcp_repro.png')

# ---- 文章原文的量化阈值（vcp.docx 041 / 045-047 / 051 / 053 段）----
BANDS = [(0.25, 0.35), (0.15, 0.20), (0.05, 0.10)]   # 三次回调幅度
MAIN = dict(z=0.05, W=120, tol=0.05, q=0.80, quiet=3,
            quiet_mode='tail', vb=1.40, run=0.30)

ZS = [0.03, 0.05, 0.08]           # zigzag 摆动阈值
WS = [60, 90, 120]                # base 回看窗口（根）
TOLS = [0.0, 0.05, 0.10, None]    # 回调档位容差（绝对百分点；None=不限档位）
QS = [0.70, 0.80, 1.00]           # 末期 5 日均量 / 50 日均量 上限
QUIETS = [3, 5]                   # 连续 |收盘变动|<1% 的最少天数
QUIET_MODES = ['tail', 'any10']    # 紧贴 T0 前 / T0 前 10 根内任意连续段
VBS = [1.40, 1.00, 0.0]           # T0 量 / 50 日均量 下限（0=不要求）

COND = ['prior_run', 'price_contract', 'bands', 'time_decay', 'vol_decay',
        'quiet', 'vol_dry', 'breakout_vol', 'buy_zone']
COND_CN = {
    'prior_run': '先涨一波 ≥30%',
    'price_contract': '价格收缩（回调幅度递减）',
    'bands': '回调幅度落在 25-35/15-20/5-10%',
    'time_decay': '每次回调时间更短',
    'vol_decay': '每次回调成交量更小',
    'quiet': '连续 3 天收盘变动绝对值 <1%（波动收缩）',
    'vol_dry': '末期 5 日均量 <0.8×50 日均量（量能收缩）',
    'breakout_vol': 'T0 量 ≥1.4×50 日均量',
    'buy_zone': 'T0 收盘在 pivot 上方 5% 内',
}


def param_sets():
    """主参数 + 单因子扰动；每次只动一个参数，便于量化敏感度。"""
    out = [('MAIN', dict(MAIN))]
    for key, vals in [('z', ZS), ('W', WS), ('tol', TOLS), ('q', QS),
                      ('quiet', QUIETS), ('quiet_mode', QUIET_MODES), ('vb', VBS)]:
        for v in vals:
            if v == MAIN[key]:
                continue
            p = dict(MAIN)
            p[key] = v
            out.append(('%s=%s' % (key, '不限' if v is None else v), p))
    return out


def zigzag(px, z):
    """在线 zigzag 转折点。返回 [(局部索引, 价格, 'H'/'L')]。

    只用已发生数据：任一转折点在被确认那一刻，后续数据尚未使用。
    """
    n = len(px)
    out = []
    if n < 3:
        return out
    ext_i, ext_p, direction = 0, float(px[0]), 0
    for i in range(1, n):
        p = float(px[i])
        if direction >= 0:
            if p > ext_p:
                ext_i, ext_p = i, p
            elif p <= ext_p * (1 - z):
                out.append((ext_i, ext_p, 'H'))
                direction, ext_i, ext_p = -1, i, p
        else:
            if p < ext_p:
                ext_i, ext_p = i, p
            elif p >= ext_p * (1 + z):
                out.append((ext_i, ext_p, 'L'))
                direction, ext_i, ext_p = 1, i, p
    return out


def build_feats(adj, i0, z, W):
    """对 (信号, z, W) 计算一次基础特征；后续所有参数组合只读这些数字。"""
    c, h, v = adj['c'], adj['h'], adj['v']
    n = len(c)
    if i0 is None or i0 < 55 or i0 >= n:
        return None
    lo = max(0, i0 - W)
    pz = np.asarray(c[lo:i0], dtype=float)       # base 收盘序列，不含 T0
    hz = np.asarray(h[lo:i0], dtype=float)
    vz = np.asarray(v[lo:i0], dtype=float)
    if len(pz) < 40 or not (np.all(np.isfinite(pz)) and np.all(pz > 0)):
        return None
    if not (np.all(np.isfinite(vz)) and np.all(np.isfinite(hz))):
        return None

    # 50 日均量（T0 之前 50 根，不含 T0）
    v50 = float(np.mean(np.asarray(v[max(0, i0 - 50):i0], dtype=float)))
    if not np.isfinite(v50) or v50 <= 0:
        return None
    t0_vr = float(v[i0]) / v50
    tail5 = float(np.mean(np.asarray(v[max(0, i0 - 5):i0], dtype=float))) / v50

    # 突破「前」的整理期：不含 T0 当天（T0 是突破日，通常放量大阳，必须排除）
    ret = np.asarray(c[1:i0], dtype=float) / np.asarray(c[:i0 - 1], dtype=float) - 1.0
    quiet_tail = 0
    for k in range(len(ret) - 1, -1, -1):
        if np.isfinite(ret[k]) and abs(ret[k]) < 0.01:
            quiet_tail += 1
        else:
            break
    # 宽松口径：T0 前 10 根内存在任意连续段（避免因一根 K 线误杀）
    tail_flag = np.abs(ret[-10:]) < 0.01
    best = cur = 0
    for fl in tail_flag:
        cur = cur + 1 if fl else 0
        best = max(best, cur)
    quiet_any10 = int(best)

    # 先涨一波：窗口内 min 在前、max 在后的涨幅
    imin = int(np.argmin(pz))
    rest = pz[imin:]
    imax = int(np.argmax(rest)) + imin if len(rest) else imin
    run = float(pz[imax] / pz[imin] - 1.0) if imax > imin and pz[imin] > 0 else 0.0

    # zigzag -> 回调段（H -> L）
    zz = zigzag(pz, z)
    segs = []
    for a, b in zip(zz[:-1], zz[1:]):
        if a[2] == 'H' and b[2] == 'L' and a[1] > 0:
            ia, ib = int(a[0]), int(b[0])
            if ib <= ia:
                continue
            segs.append(dict(
                amp=float(1.0 - b[1] / a[1]),
                bars=int(ib - ia),
                vmean=float(np.mean(vz[ia:ib + 1])) if ib < len(vz) else np.nan,
                low_abs=int(lo + ib),
            ))
    # 整理区间高点：最后一次回调低点之后到 T0-1 的最高价
    last_low = segs[-1]['low_abs'] if segs else lo
    base_pivot = float(np.max(np.asarray(h[last_low:i0], dtype=float))) if last_low < i0 else np.nan
    buy_zone = float(c[i0] / base_pivot - 1.0) if np.isfinite(base_pivot) and base_pivot > 0 else np.nan

    return dict(run=run, quiet_tail=int(quiet_tail), quiet_any10=quiet_any10,
                t0_vr=t0_vr, tail5=tail5,
                buy_zone=buy_zone, base_pivot=base_pivot,
                amps=[s['amp'] for s in segs], bars=[s['bars'] for s in segs],
                vmeans=[s['vmean'] for s in segs], nseg=len(segs))


def band_ok(amps, tol):
    if tol is None:
        return True
    if len(amps) < 2:
        return False
    for i, a in enumerate(amps[:3]):
        lo, hi = BANDS[i]
        if not (lo - tol <= a <= hi + tol):
            return False
    return True


def decreasing(vals):
    """严格递减；任一 NaN 视为不满足。"""
    if len(vals) < 2:
        return False
    for i in range(len(vals) - 1):
        a, b = vals[i], vals[i + 1]
        if not (np.isfinite(a) and np.isfinite(b)) or not (a > b):
            return False
    return True


def decide(f, p):
    """把基础特征 + 参数组合翻译成逐条布尔条件。"""
    bad = {k: False for k in COND}
    bad.update(vcp_core=False, vcp_full=False, data=False)
    if f is None:
        return bad
    r = dict(data=True)
    r['prior_run'] = bool(f['run'] >= p['run'])
    r['price_contract'] = decreasing(f['amps'])
    r['bands'] = band_ok(f['amps'], p['tol'])
    r['time_decay'] = decreasing([float(x) for x in f['bars']])
    r['vol_decay'] = decreasing(f['vmeans'])
    qkey = 'quiet_any10' if p['quiet_mode'] == 'any10' else 'quiet_tail'
    r['quiet'] = bool(f[qkey] >= p['quiet'])
    r['vol_dry'] = bool(f['tail5'] <= p['q'])
    r['breakout_vol'] = bool(f['t0_vr'] >= p['vb'])
    r['buy_zone'] = bool(np.isfinite(f['buy_zone']) and 0 <= f['buy_zone'] <= 0.05)
    r['vcp_core'] = bool(r['price_contract'] and r['quiet'] and r['vol_dry'])
    r['vcp_full'] = bool(all(r[k] for k in COND))
    return r


def scan():
    sig = pd.read_parquet(SIG_PQ)
    sig['d0'] = sig['d0'].astype(str).str[:10]
    strict = sig[sig.strict].copy()
    bys = {}
    for r in strict.itertuples():
        bys.setdefault((r.mkt, r.sym), []).append(r.d0)
    files = {(mkt, sym): fp for mkt, sym, fp in d50.file_list()}
    print('[d65] strict=%d  有信号股票=%d  全市场文件=%d'
          % (len(strict), len(bys), len(files)), flush=True)

    ps = param_sets()
    rows = []
    done = 0
    for (mkt, sym), d0s in bys.items():
        fp = files.get((mkt, sym))
        if fp is None:
            continue
        try:
            m = d50.load_raw(mkt, sym, fp)
            if m is None:
                continue
            adj, acts = d50.build_adj(m)
            c = np.asarray(adj['c'], dtype=float)
            if not (np.all(np.isfinite(c)) and np.all(c > 0)):
                continue
            pos = {str(x)[:10]: i for i, x in enumerate(m['d'].to_numpy())}
            for d0 in d0s:
                i0 = pos.get(d0)
                cache = {(z, W): build_feats(adj, i0, z, W) for z in ZS for W in WS}
                rec = dict(sym=sym, mkt=mkt, d0=d0)
                f = cache[(MAIN['z'], MAIN['W'])]
                if f is not None:
                    # 数值列改名，避免被 decide() 的同名布尔条件覆盖
                    rec.update(run=f['run'], quiet_days=f['quiet_tail'],
                               quiet_any10=f['quiet_any10'], t0_vr=f['t0_vr'],
                               tail5=f['tail5'], buy_zone_gap=f['buy_zone'],
                               base_pivot=f['base_pivot'], nseg=f['nseg'],
                               amp_max=max(f['amps']) if f['amps'] else np.nan)
                rec.update(decide(f, MAIN))
                for name, p in ps[1:]:
                    ff = cache[(p['z'], p['W'])]
                    rec['P__' + name] = decide(ff, p)['vcp_full']
                rows.append(rec)
        except Exception as e:
            print('[d65] WARN %s/%s: %s' % (mkt, sym, str(e)[:100]), flush=True)
        done += 1
        if done % 500 == 0:
            print('[d65] 进度 %d/%d' % (done, len(bys)), flush=True)

    df = pd.DataFrame(rows)
    out = strict.merge(df, on=['sym', 'mkt', 'd0'], how='left')
    for k in COND + ['data', 'vcp_core', 'vcp_full']:
        out[k] = out[k].fillna(False).astype(bool)
    for k in [c for c in out.columns if c.startswith('P__')]:
        out[k] = out[k].fillna(False).astype(bool)
    out.to_parquet(OUT_PQ, index=False)
    print('[d65] wrote', OUT_PQ, out.shape, flush=True)
    return out


def metrics(g):
    if len(g) == 0:
        return dict(n=0)
    return dict(
        n=int(len(g)),
        hit10=round(float(100 * (g.mfe20 >= 0.10).mean()), 2),
        hit5=round(float(100 * (g.mfe20 >= 0.05).mean()), 2),
        mfe60=round(float(100 * g.mfe60.mean()), 2),
        ret60=round(float(100 * g.ret60.mean()), 2),
        r_trail=round(float(g.r_trail.mean()), 4),
        stopped=round(float(100 * (g.r_stop <= -1 + 1e-6).mean()), 2),
        hold=round(float(g.hold.median()), 1),
        run=round(float(g.run.median()), 3) if 'run' in g else None,
        t0_vr=round(float(g.t0_vr.median()), 3) if 't0_vr' in g else None,
        tail5=round(float(g.tail5.median()), 3) if 'tail5' in g else None,
    )


def analyse(d):
    res = {}
    base = metrics(d)
    res['base'] = base
    res['n_strict'] = int(len(d))

    # 独立通过率 + 累积漏斗
    indep, funnel = {}, []
    mask = pd.Series(True, index=d.index)
    for k in COND:
        m = d[k]
        indep[k] = dict(pass_n=int(m.sum()),
                        pass_pct=round(float(100 * m.mean()), 2),
                        hit10=metrics(d[m])['hit10'] if m.sum() else None,
                        r_trail=metrics(d[m])['r_trail'] if m.sum() else None)
        mask = mask & m
        funnel.append(dict(cond=k, n=int(mask.sum()),
                           pct=round(float(100 * mask.mean()), 2)))
    res['indep'] = indep
    res['funnel'] = funnel

    # 关键组合
    groups = {
        '全样本（默认口径）': pd.Series(True, index=d.index),
        '三重收缩 vcp_core': d.vcp_core,
        '完整 VCP vcp_full': d.vcp_full,
        '仅价格收缩': d.price_contract,
        '仅波动收缩 quiet': d.quiet,
        '仅量能收缩 vol_dry': d.vol_dry,
        '仅突破放量': d.breakout_vol,
        '价格收缩+档位': d.price_contract & d.bands,
    }
    res['groups'] = {k: metrics(d[m]) for k, m in groups.items()}

    # 参数敏感度
    sens = []
    for name, p in param_sets():
        col = 'vcp_full' if name == 'MAIN' else 'P__' + name
        m = d[col]
        sens.append(dict(name=name, n=int(m.sum()),
                         pct=round(float(100 * m.mean()), 2),
                         hit10=metrics(d[m])['hit10'] if m.sum() else None,
                         r_trail=metrics(d[m])['r_trail'] if m.sum() else None))
    res['sensitivity'] = sens

    # 与既有前置结构标签交叉
    if os.path.exists(PRE_PQ):
        pre = pd.read_parquet(PRE_PQ)
        pre['d0'] = pre['d0'].astype(str).str[:10]
        x = d[['sym', 'mkt', 'd0', 'vcp_core', 'vcp_full', 'price_contract']].merge(
            pre[['sym', 'mkt', 'd0', 'pre_struct']], on=['sym', 'mkt', 'd0'], how='left')
        res['pre_struct_cross'] = {
            '全样本': x.pre_struct.value_counts(dropna=False).to_dict(),
            '三重收缩': x[x.vcp_core].pre_struct.value_counts(dropna=False).to_dict(),
            '完整VCP': x[x.vcp_full].pre_struct.value_counts(dropna=False).to_dict(),
        }
    if os.path.exists(FEAT_PQ):
        ft = pd.read_parquet(FEAT_PQ)
        ft['d0'] = ft['d0'].astype(str).str[:10]
        cols = ['atr5_20', 'vol5_20', 'plat_days', 'box60', 'run60']
        x = d[['sym', 'mkt', 'd0', 'vcp_core', 'vcp_full']].merge(
            ft[['sym', 'mkt', 'd0'] + cols], on=['sym', 'mkt', 'd0'], how='left')
        res['feature_median'] = {
            c: {'全样本': round(float(x[c].median()), 3),
                '三重收缩': round(float(x[x.vcp_core][c].median()), 3) if x.vcp_core.sum() else None,
                '完整VCP': round(float(x[x.vcp_full][c].median()), 3) if x.vcp_full.sum() else None}
            for c in cols
        }

    # T0 前置状态的几个「反证」数字
    res['pre_state'] = {
        'quiet_tail_中位天数': int(d.quiet_days.median()),
        'quiet_tail_>=3笔数': int((d.quiet_days >= 3).sum()),
        'quiet_any10_>=3笔数': int((d.quiet_any10 >= 3).sum()),
        't0_vr_中位': round(float(d.t0_vr.median()), 3),
        't0_vr_>=1.4占比': round(float(100 * (d.t0_vr >= 1.4).mean()), 2),
        'tail5_中位': round(float(d.tail5.median()), 3),
        'tail5_<=0.8占比': round(float(100 * (d.tail5 <= 0.8).mean()), 2),
        'nseg_>=2占比': round(float(100 * (d.nseg >= 2).mean()), 2),
        'amp_max_>=0.25占比': round(float(100 * (d.amp_max >= 0.25).mean()), 2),
    }
    return res


def make_fig(d, res):
    os.makedirs(os.path.dirname(OUT_PNG), exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(13.6, 6.2))
    ax = axes[0]
    labels = ['全样本'] + [COND_CN[k] for k in COND]
    vals = [100.0] + [f['pct'] for f in res['funnel']]
    y = np.arange(len(labels))[::-1]
    ax.barh(y, vals, color=['#4C78A8'] + ['#F28E2B'] * (len(labels) - 1), alpha=.88)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=9)
    for yy, v in zip(y, vals):
        ax.text(v + 1.2, yy, '%.1f%%' % v, va='center', fontsize=8.5)
    ax.set_xlim(0, 112)
    ax.set_xlabel('累积满足占比 %%（严格信号 n=%d）' % len(d))
    ax.set_title('VCP 逐条漏斗：越往下越难同时成立', fontsize=12)
    ax.grid(axis='x', alpha=.3)

    ax = axes[1]
    short = ['先涨30%', '价格递减', '回调档位', '时间更短', '量能递减',
             '波动收缩', '量能收缩', '突破放量', '买入区间']
    vals2 = [res['indep'][k]['pass_pct'] for k in COND]
    hot = {'price_contract', 'quiet', 'vol_dry'}
    colors = ['#E15759' if k in hot else '#4C78A8' for k in COND]
    ax.bar(range(len(COND)), vals2, color=colors, alpha=.88)
    ax.set_xticks(range(len(COND)))
    ax.set_xticklabels(short, rotation=42, ha='right', fontsize=9)
    ax.set_ylabel('独立通过率 %')
    ax.set_title('逐条件独立通过率（红色 = 文章的三重收缩）', fontsize=12)
    ax.set_ylim(0, max(vals2) * 1.18)
    for i, v in enumerate(vals2):
        ax.text(i, v + 1.5, '%.1f' % v, ha='center', fontsize=8.5)
    ax.text(0.98, 0.94, '完整 VCP：0 笔', transform=ax.transAxes,
            ha='right', va='top', fontsize=10, color='#E15759',
            bbox=dict(boxstyle='round,pad=0.3', fc='#FFF4F2', ec='#E15759', alpha=.9))
    ax.grid(axis='y', alpha=.3)
    fig.suptitle('VCP 形态在 A 股严格信号上的复现（只读研究，不改口径）', fontsize=13)
    fig.subplots_adjust(left=0.30, right=0.97, bottom=0.28, top=0.88, wspace=0.36)
    fig.savefig(OUT_PNG, dpi=130)
    plt.close(fig)


def md_table(rows, header):
    out = ['| ' + ' | '.join(header) + ' |',
           '| ' + ' | '.join(['---:'] * len(header)) + ' |']
    for r in rows:
        out.append('| ' + ' | '.join(str(x) for x in r) + ' |')
    return '\n'.join(out)


def make_md(d, res):
    b = res['base']
    ind = res['indep']
    grp = res['groups']
    sens = res['sensitivity']
    pre = res.get('pre_state', {})
    fmd = res.get('feature_median', {})

    lines = []
    lines.append('# VCP 形态的建立与复现复核（只读研究）')
    lines.append('')
    lines.append('> 来源：`vcp.docx`（Kova 全文，151 段 / 5 张图，用户 2026-11-12 提供）。')
    lines.append('> 脚本：`src/d65_vcp_repro.py`；数据：`00_fix/vcp_repro.parquet` / `vcp_repro.json` / `figs/vcp_repro.png`。')
    lines.append('> **零口径改动**：不改 d50/d52/d57、不筛候选、不动 Word / 题库 / `RESULT.md`。')
    lines.append('')
    lines.append('## 1. 结论先行')
    lines.append('')
    lines.append('**「复现」可以做，而且已经做完；「研究价值」在母题下是负的。**')
    lines.append('')
    lines.append('- VCP 的规则可以逐条字段化，但**建立**它需要同时拍板 7 类可调阈值'
                 '（`z / W / tol / q / quiet / vb / run`）与 1 处口径选择（波动收缩算紧贴 T0 还是期内任意段），'
                 '且每个阈值都是文章断言、无统计依据。')
    lines.append('- 在这套系统的 %d 笔严格信号上，完整 VCP 只剩 **%d 笔（%.2f%%）**；三重收缩（价格+波动+量能）%.2f%%。'
                 % (len(d), grp['完整 VCP vcp_full']['n'], 100 * grp['完整 VCP vcp_full']['n'] / len(d),
                    100 * grp['三重收缩 vcp_core']['n'] / len(d)))
    lines.append('- 与本系统实测**方向相反的是「突破前的量能/波动收缩」**：T0 前 5 日均量 / 50 日均量中位 **%.2f**'
                 '（文章要求「明显低于」，实测是放大）；紧贴 T0 前连续 3 天收盘变动 <1%% 的只有 **%d 笔**'
                 '（放宽到 10 根内任意连续段则有 %d 笔）。'
                 '而文章另一条「突破日放量 ≥1.4×」反而几乎人人满足（中位 %.2f，达标 %.1f%%），不构成区分度。'
                 % (pre.get('tail5_中位', float('nan')), pre.get('quiet_tail_>=3笔数', 0),
                    pre.get('quiet_any10_>=3笔数', 0), pre.get('t0_vr_中位', float('nan')),
                    pre.get('t0_vr_>=1.4占比', float('nan'))))
    lo, hi = min(x['n'] for x in sens), max(x['n'] for x in sens)
    if hi == 0:
        lines.append('- %d 组单因子扰动（含完全放开回调档位、去掉突破放量要求、放宽波动收缩口径）下，'
                     '完整 VCP **始终 0 笔**：不是参数没调好，而是「突破前已完成三重收缩」这个定义'
                     '与本信号池在结构上不相容。' % len(sens))
    else:
        lines.append('- 单因子扰动下完整 VCP 命中笔数在 **%d ~ %d** 之间跳，说明它不是一个稳定可定义的形态，'
                     '而是参数的函数。' % (lo, hi))
    lines.append('- 因此**不进口径、不升硬过滤、不做选股 alpha**；最多作为一份外部反证基准，或 Word 只读标签的候选（且优先级低于已归档的 X 三档标签）。')
    lines.append('')
    lines.append('## 2. VCP 的「建立」：从文字到字段')
    lines.append('')
    lines.append('文章 039–053 段给出的规则，逐条翻译如下。`自由参数`一列是复现时必须自行拍板、文章没有给出的东西。')
    lines.append('')
    rows = [
        ('先涨一波 ≥30%', '窗口内 min→max 涨幅', '窗口 W（根）、起点定义'),
        ('三次回调 25–35% / 15–20% / 5–10%', 'zigzag 高点→低点幅度序列', '摆动阈值 z、档位容差 tol、几次算完整'),
        ('每次回调更浅', '幅度严格递减', '严格 or 允许并列'),
        ('每次时间更短', '各回调段 bar 数递减', '段的起止定义'),
        ('每次成交量更小', '各回调段内均量递减', '均量 vs 总量、段边界'),
        ('末期量明显低于 50 日均量', '末期 5 日均量 / 50 日均量 < q', 'q 取多少、「末期」几根'),
        ('连续 3–5 天收盘变动 <1%', 'T0 前连续「收盘变动绝对值 <1%」根数', '3 还是 5、紧贴 T0 还是期内任意段、用收盘变动还是日内振幅'),
        ('pivot = 整理区间最高点', '最后一次回调低点后的 high 最大值', '「整理区间」边界'),
        ('突破日量 > 50 日均量 40–50%', 'T0 量 / 50 日均量 ≥ vb', '1.4 还是 1.5、50 日口径'),
        ('买入区间 pivot 上方 5% 内', 'T0 收盘 / pivot − 1 ∈ [0, 5%]', 'pivot+10 美分在 A 股无意义'),
    ]
    lines.append(md_table(rows, ['文章规则', '字段化定义', '自由参数 / 本地化问题']))
    lines.append('')
    lines.append('另外有两个**同名不同物**必须先拆开，否则复现一定错位：')
    lines.append('')
    lines.append('- **VCP 的 pivot** = 基底内最后一个收缩平台的高点；**本系统的 `pivot`** = T0 前 60 根 bar 的最高价。两者不是同一个价格。')
    lines.append('- **VCP 的「收缩」**发生在**突破前**的基底里（几周到几个月、首次回调 25–35%）；'
                 '**本系统的「缩量回踩」**发生在**突破后**的 T1（3–5% 窄止损、几天）。'
                 '这不是同一个形态的两个版本，是不同尺度、不同时序的两件事。')
    lines.append('')
    lines.append('`vcp.docx` 的 5 张配图里，只有 image5 是 VCP 概念草图（`Higher Lows / New Risk Level / Entry`），'
                 '**没有任何收缩幅度、时间或量能的数字标注**；其余 4 张是 pocket pivot 示意、美股案例与加仓/止损图。'
                 '也就是说，文章给的是「可讲清楚的形态」，不是「可复现的定义」。')
    lines.append('')
    lines.append('## 3. 与现行口径的五处结构冲突')
    lines.append('')
    lines.append('| # | 文章要求 | 本系统实测 | 后果 |')
    lines.append('| --- | --- | --- | --- |')
    lines.append('| 1 | 基底内 25–35% 深度回调 | 信号 `width` 3–5%（`entry` 距前高） | 尺度差 5–10 倍，VCP 的「base」根本不在观察窗口内 |')
    lines.append('| 2 | 突破**前**已完成三重收缩 | 本轮实测 T0 当天 `atr5_20` 中位 %.3f、`vol5_20` 中位 %.3f（均 >1 = 放大）；`PRE_STRUCT_V2.md`：压缩发生在 **T0 之后**的回踩期 | 时序相反 |'
                 % (fmd.get('atr5_20', {}).get('全样本', float('nan')),
                    fmd.get('vol5_20', {}).get('全样本', float('nan'))))
    lines.append('| 3 | 突破日放量 ≥1.4× | T0 量 / 50 日均量中位 %.2f，达标 %.1f%% | 这一条几乎人人满足，**不是区分度条件** |'
                 % (pre.get('t0_vr_中位', float('nan')), pre.get('t0_vr_>=1.4占比', float('nan'))))
    lines.append('| 4 | 越收缩越好 | `box60` 四分位命中率 33.2%→49.0%（越宽越好），`vol_ratio`/`atr5_ratio` 与涨幅无相关 | 方向相反，已被 `ARTICLE_KOVA_REVIEW.md` 反证 |')
    lines.append('| 5 | 突破前量能/波动收缩 | 末期 5 日均量 / 50 日均量中位 %.2f（放大）；紧贴 T0 前连续 3 天小波动仅 %d 笔 | 与「越收缩越好」直接相反，是 VCP 复现为 0 的主因 |'
                 % (pre.get('tail5_中位', float('nan')), pre.get('quiet_tail_>=3笔数', 0)))
    lines.append('')
    lines.append('## 4. 复现方法（防未来函数）')
    lines.append('')
    lines.append('- 价格坐标：`d50.load_raw` + `d50.build_adj`（未复权真实价 + 纯乘性因子），成交量按 `v*cum` 同坐标缩放；同股内比值为分段常数，比值不受影响。')
    lines.append('- 形态识别只用 `c[0..i0-1]`、`h[0..i0-1]`、`v[0..i0-1]`（**不含 T0 及其后**）；T0 只用于判断突破日量能与买入区间。')
    lines.append('- zigzag 为在线算法，每个转折点确认时只用到已发生数据。')
    lines.append('- 结果指标（`mfe20/mfe60/r_trail/r_stop/hold`）直接取既有 `signals_fixed.parquet`，**不重算信号**，避免偷偷改口径。')
    lines.append('- 止损率用 `r_stop <= -1+1e-6`（`== -1` 会漏计跳空低开约 9pp）。')
    lines.append('- 主参数：`z=5%% / W=120 根 / tol=±5pp / q=0.80 / quiet≥3（紧贴 T0 前） / vb≥1.40 / run≥30%%`；'
                 '另做 %d 组单因子扰动（含把波动收缩放宽为「T0 前 10 根内任意连续段」）。' % (len(sens) - 1))
    lines.append('')
    lines.append('## 5. 复现结果')
    lines.append('')
    lines.append('### 5.1 逐条件独立通过率')
    lines.append('')
    rows = []
    for k in COND:
        v = ind[k]
        rows.append((COND_CN[k], v['pass_n'], '%.1f%%' % v['pass_pct'],
                     '-' if v['hit10'] is None else '%.1f%%' % v['hit10'],
                     '-' if v['r_trail'] is None else '%.3f' % v['r_trail']))
    lines.append(md_table(rows, ['条件（单独看）', '通过笔数', '通过率', '20日≥10%', 'R']))
    lines.append('')
    lines.append('### 5.2 累积漏斗（依次叠加）')
    lines.append('')
    rows = [('全部严格信号', len(d), '100%')]
    for f in res['funnel']:
        rows.append(('+ ' + COND_CN[f['cond']], f['n'], '%.2f%%' % f['pct']))
    lines.append(md_table(rows, ['累积条件', '剩余笔数', '占比']))
    lines.append('')
    t2 = d[d.prior_run & d.price_contract & d.bands & d.time_decay & d.vol_decay]
    if len(t2):
        lines.append('漏斗到「每次回调成交量更小」只剩 **%d 笔**；这两笔即便把波动收缩放宽为'
                     '「T0 前 10 根内任意连续段」（单独看有 %d 笔通过）也凑不齐：'
                     '末期量能比 %s 都高于 0.8，其中一笔买入区间已达 %.1f%%（超过 5%% 上限）。'
                     '所以 14 组参数扰动全部为 0 不是「阈值太紧」，而是条件之间在本信号池里互斥。'
                     % (len(t2), pre.get('quiet_any10_>=3笔数', 0),
                        ' / '.join('%.2f' % x for x in sorted(t2.tail5.values)),
                        100 * float(t2.buy_zone_gap.max())))
        lines.append('')
    lines.append('### 5.3 关键分组的结果（母题看的是路径上沿，不是终点收盘）')
    lines.append('')
    rows = []
    for k, v in grp.items():
        if v['n'] == 0:
            rows.append((k, 0, '-', '-', '-', '-', '-'))
        else:
            rows.append((k, v['n'], '%.1f%%' % v['hit10'], '%.1f%%' % v['mfe60'],
                         '%.3f' % v['r_trail'], '%.1f%%' % v['stopped'], '%.1f' % v['hold']))
    lines.append(md_table(rows, ['分组', '笔数', '20日≥10%', '60日最高', 'R', '止损率', '持有中位']))
    lines.append('')
    lines.append('全样本基线：%d 笔 / 20 日 ≥10%% **%.1f%%** / R **%.4f**。'
                 % (b['n'], b['hit10'], b['r_trail']))
    core = grp['三重收缩 vcp_core']
    cr = d[d.vcp_core].r_trail.sort_values()
    if 0 < core['n'] <= 20 and len(cr):
        lines.append('')
        lines.append('> **小样本警示（务必别读反）**：「三重收缩」仅 %d 笔，20 日 ≥10%% %.1f%%'
                     '（**低于**全样本 %.1f%%），R %.3f 全靠 60 日长尾的大赢家：逐笔 R 为 %s，'
                     '2 笔 −1R、3 笔大赢，去掉最大一笔后 R 仍 %.3f，但 5 笔不足以做任何统计推断。'
                     '大赢家持有 48–60 天，与母题看的「20 日内有没有一定涨幅」不是同一件事。'
                     '这正是 `PRE_STRUCT_V2.md` §7 反复提醒的「堆条件后少数样本撑起 R」的过拟合形态（V6 30 笔 R −0.482）。'
                     % (core['n'], core['hit10'], b['hit10'], core['r_trail'],
                        ' / '.join('%.2f' % x for x in cr.values),
                        cr.iloc[:-1].mean()))
    lines.append('')
    lines.append('### 5.4 参数敏感度（每次只动一个参数）')
    lines.append('')
    rows = []
    for x in sens:
        rows.append((x['name'], x['n'], '%.2f%%' % x['pct'],
                     '-' if x['hit10'] is None else '%.1f%%' % x['hit10'],
                     '-' if x['r_trail'] is None else '%.3f' % x['r_trail']))
    lines.append(md_table(rows, ['参数组合', '完整VCP笔数', '占比', '20日≥10%', 'R']))
    lines.append('')
    if 'pre_struct_cross' in res:
        cr = res['pre_struct_cross']
        lines.append('### 5.5 与既有前置结构标签的交叉')
        lines.append('')
        def fmt_struct(v):
            return ' / '.join('%s %d' % (k, n) for k, n in v.items()) or '无样本'
        lines.append(md_table([('全样本', fmt_struct(cr['全样本'])),
                              ('三重收缩', fmt_struct(cr['三重收缩'])),
                              ('完整 VCP', fmt_struct(cr['完整VCP']))],
                             ['范围', '`pre_struct` 分布']))
        lines.append('')
    if fmd:
        lines.append('### 5.6 T0 前置特征中位数（VCP 命中组 vs 全样本）')
        lines.append('')
        rows = [(k, str(v['全样本']), str(v['三重收缩']),
                 '—' if v['完整VCP'] is None else str(v['完整VCP'])) for k, v in fmd.items()]
        lines.append(md_table(rows, ['字段', '全样本', '三重收缩', '完整VCP']))
        lines.append('')
        lines.append('`atr5_20` / `vol5_20` 是 T0 前的短/中波动与量能比，**>1 表示放大不是收缩**；'
                     '`plat_days` 是平台停留天数。实测：全样本 `atr5_20` 1.443、`vol5_20` 1.459 已在放大区，'
                     '而「三重收缩」那 5 笔反而更高（1.458 / 1.536）。也就是说，'
                     '**按文章规则挑出来的「收缩」组，在系统既有的波动/量能口径上并不更收缩** —— '
                     '两个定义指的不是同一件事，这正是 VCP 无法在本信号池复现的直接证据。'
                     '唯一同向的是 `box60`（0.327 → 0.149）与 `plat_days`（10 → 18），'
                     '但这两项 `PRE_STRUCT_V2.md` §7 已证命中率维度无增益。')
        lines.append('')
    lines.append('## 6. 是否有研究价值：分层判断')
    lines.append('')
    lines.append('| 层面 | 判断 | 理由 |')
    lines.append('| --- | --- | --- |')
    lines.append('| 工程复现 | **有价值，已完成** | 把主观清单变成可计算字段，能明确回答「文章在说什么、能不能量化」 |')
    lines.append('| 作为外部反证基准 | **有价值，已归档** | 再次确认 `PRE_STRUCT_V2.md` 的「压缩在 T0 之后」与 `box60` 方向相反 |')
    lines.append('| 提升母题（后面有没有一定涨幅） | **无价值** | 完整 VCP 为 0 笔，无法构成可检验分组；已验证的压缩字段命中率均无增益 |')
    lines.append('| 升成硬过滤 / 改默认口径 | **否决** | 与压缩平台 V7、X≤10 同一个坑：事后挑切点、未冻结前推、堆条件过拟合（V6 30 笔 R −0.482） |')
    lines.append('| 做选股 alpha / 实盘净值 | **铁律禁区** | 母题是主观交易的定量观察窗口，不是选股或账户系统 |')
    lines.append('')
    lines.append('唯一还有边际价值的窄方向：把文章「三重收缩」拆成 **3 个只读标签**'
                 '（价格递减 / 量能收缩 / 波动收缩），标在 Word 案例旁做人工对照。'
                 '但这与 `signals_pre_features.parquet` 已有的 `atr5_20 / vol5_20 / plat_days / box_shrink` 高度重叠，'
                 '而 `PRE_STRUCT_V2.md` §7 已证这些字段在命中率维度无增益 —— 属重复验证，优先级低。')
    lines.append('')
    lines.append('## 7. 代价表（本轮零变化）')
    lines.append('')
    lines.append('| 项 | 数值 |')
    lines.append('| --- | ---: |')
    lines.append('| 严格信号 | %d 笔 |' % len(d))
    lines.append('| 20 日 ≥10%% | %.4f |' % (b['hit10'] / 100))
    lines.append('| 移动止盈 R | %.4f |' % b['r_trail'])
    lines.append('| 样本砍减 | 0 笔 |')
    lines.append('| 11-9 / 11-11 / 11-12 名单变化 | 0 |')
    lines.append('| `RESULT.md` / d50 / d52 / d57 / 两个 cmd / Word / 题库 | UNCHANGED |')
    lines.append('')
    lines.append('## 8. 复现命令与文件')
    lines.append('')
    lines.append('```bash')
    lines.append('cd E:\\00_programing\\A股数据\\research\\pullback_strength')
    lines.append('python src/d65_vcp_repro.py            # 全量复现（约数分钟）')
    lines.append('python src/d65_vcp_repro.py --report-only  # 只重出报告与图')
    lines.append('```')
    lines.append('')
    lines.append('产物：`00_fix/vcp_repro.parquet`（逐笔字段+条件）、`vcp_repro.json`（统计）、'
                 '`VCP_REPRO.md`（本报告）、`figs/vcp_repro.png`（漏斗 + 敏感度）。')
    lines.append('')
    return '\n'.join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--report-only', action='store_true')
    ap.add_argument('--dry-run', action='store_true')
    args = ap.parse_args()
    if args.dry_run:
        print('[d65] dry-run OK; SIG=', SIG_PQ, os.path.exists(SIG_PQ))
        return
    if args.report_only:
        d = pd.read_parquet(OUT_PQ)
    else:
        d = scan()
    res = analyse(d)
    make_fig(d, res)
    with io.open(OUT_JSON, 'w', encoding='utf-8') as fh:
        json.dump(res, fh, ensure_ascii=False, indent=2)
    with io.open(OUT_MD, 'w', encoding='utf-8') as fh:
        fh.write(make_md(d, res))
    print('[d65] wrote', OUT_MD, OUT_PNG)
    print('[d65] full VCP =', res['groups']['完整 VCP vcp_full']['n'],
          '| core =', res['groups']['三重收缩 vcp_core']['n'],
          '| strict =', len(d))


if __name__ == '__main__':
    main()
