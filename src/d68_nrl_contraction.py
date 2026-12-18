# -*- coding: utf-8 -*-
"""d68_nrl_contraction.py — 按用户 2026-11-12 15:46 重新定义复现（只读）

用户定义（「以前」= 每次 run after close 研究过的现行规则）：
    过去 60 根 bar 的高点 → 第一段上涨出现前高突破（T0，同 d50 首破锚点）
    → 突破后回落的第一个低点 = New Risk Level（NRL）
    → 盘整时出现**两个 higher lows**（HL1 / HL2）
    → **配合波动率压缩 / 波动收缩**（沿用现行 Word 的 ③缩量 v/vol20<=0.75、
      ④ TR/ATR20<=0.70、⑤ ATR5/ATR20<=0.85；再加盘整后半段箱体相对前半段收缩）
    → 第二个 higher low 的确认日收盘进场 → **止损挂 NRL**。

与现行每日口径的关系（明确哪些沿用、哪些不套）：
  - 沿用：T0 首破定义（L=60）、三条压缩阈值（d50.VOLR / TRR / ATR5R）、
    真实价+纯乘性 adj、异常/公司行动窗口剔除、15% 移动止盈与 60 根结果窗。
  - 不套：`width=(E-P)/E ∈ [3%,5%)`、`E>P` 站上前高、`E<T0收盘` 真回踩、
    以及「盘中跌破 P 就作废」—— 这四条都绑在前高止损上；新版止损锚点是 NRL，
    且用户明确 NRL 可低于前高（shakeout）。因此必须回首破事件池重扫。
  - 不套 VCP「突破前 base 三重收缩」；本轮的收缩发生在**突破后的盘整期**。

只读：不改 d50/d52/d57 / 两个 cmd / Word / 题库 / RESULT.md / 名单。

输出：
  00_fix/nrl_contraction.parquet / .json / NRL_CONTRACTION.md / figs/nrl_contraction.png
  figs/nrl_contraction_cases/case_01..10.png · figs/nrl_contraction_cases_overview.png
  NRL_CONTRACTION_CASES.md · NRL_CONTRACTION_CASES.html（自包含画廊）
"""
import os
import sys
import json
import base64
import argparse
import html as html_mod
import numpy as np
import pandas as pd
from concurrent.futures import ProcessPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import d50_fix_price_base as d50
import d66_nrl_stop as d66

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei']
plt.rcParams['axes.unicode_minus'] = False

FIX = d50.OUT
OUT_PQ = os.path.join(FIX, 'nrl_contraction.parquet')
OUT_JSON = os.path.join(FIX, 'nrl_contraction.json')
OUT_MD = os.path.join(FIX, 'NRL_CONTRACTION.md')
OUT_PNG = os.path.join(FIX, 'figs', 'nrl_contraction.png')
CASEDIR = os.path.join(FIX, 'figs', 'nrl_contraction_cases')
OVERVIEW = os.path.join(FIX, 'figs', 'nrl_contraction_cases_overview.png')
CASES_MD = os.path.join(FIX, 'NRL_CONTRACTION_CASES.md')
CASES_HTML = os.path.join(FIX, 'NRL_CONTRACTION_CASES.html')

L = d50.L                    # 60 根 bar 前高
H = 60                       # 结果窗口
W = 40                       # 盘整搜索窗
R, GAP = 2, 3                # 分形低点半径 / 低点最小间隔
VOLR, ATR5R, TRR = d50.VOLR, d50.ATR5R, d50.TRR   # 0.75 / 0.85 / 0.70
BOX_SHRINK = 0.90            # 盘整后半段箱体 / 前半段箱体 上限
SEED = 20261112
EXCLUDE = {'603499', '600759'}
UP, DN = '#d64545', '#2e9e6b'
BLUE, ORANGE, RED, GREY, PURPLE = '#4b8bf5', '#e8a13a', '#c0392b', '#8b98ab', '#7a6cf0'

QUOTA = [
    ('情况一 NRL>前高', 3, [('win', 2), ('lose', 1)]),
    ('情况二·已站回前高', 4, [('win', 2), ('lose', 2)]),
    ('情况二·仍在前高下', 3, [('win', 1), ('lose', 2)]),
]


# ---------------- 扫描 ----------------

def indicators(adj):
    """与 d50.calc 同源：TR/ATR20、ATR5/ATR20、量/20日均量。"""
    h, l, c, v = adj['h'], adj['l'], adj['c'], adj['v']
    pc = np.roll(c, 1)
    pc[0] = c[0]
    tr = np.maximum(h - l, np.maximum(np.abs(h - pc), np.abs(l - pc)))
    S = pd.Series
    atr20 = S(tr).rolling(20).mean().to_numpy()
    atr5 = S(tr).rolling(5).mean().to_numpy()
    vol20 = S(v).rolling(20).mean().to_numpy()
    return tr, atr20, atr5, vol20


def amp(h, l, c, a, b):
    """区间箱体振幅（相对均价），用于「波动收缩」判据。"""
    if b - a < 3:
        return np.nan
    hh, ll, cc = h[a:b + 1], l[a:b + 1], c[a:b + 1]
    m = float(np.mean(cc))
    return (float(np.max(hh)) - float(np.min(ll))) / m if m > 0 else np.nan


def scan_one(arg):
    mkt, sym, fp = arg
    try:
        m = d50.load_raw(mkt, sym, fp)
        if m is None or len(m) < L + H + 30:
            return None
        adj, _ = d50.build_adj(m)
        c, h, l, v = adj['c'], adj['h'], adj['l'], adj['v']
        n = len(c)
        if not (np.all(np.isfinite(c)) and np.all(c > 0)):
            return None
        tr, atr20, atr5, vol20 = indicators(adj)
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
        rmin = d66.rolling_min_centered(l, R)

        rows = []
        for i in np.flatnonzero(breakout):
            P = prior_high[i]
            if not np.isfinite(P) or P <= 0:
                continue
            a, b = max(0, i - L), min(n - 1, i + 70 + H)
            if badcum[b + 1] - badcum[a] > 0:
                continue
            end = min(i + W, n - H - 2)
            if end <= i + 3:
                continue
            sw = d66.swing_lows(l, rmin, i + 1, end, R, GAP)
            if len(sw) < 3:
                continue
            (k0, L0, cf0), (k1, L1, cf1), (k2, L2, cf2) = sw[0], sw[1], sw[2]
            # 两个 higher lows + NRL 必须是突破后真实回落的首低
            if not (L1 > L0 and L2 > L1 and L0 < c[i]):
                continue
            j = cf2
            if j + H + 1 > n or j <= k2:
                continue
            E = float(c[j])
            if E <= L0:
                continue
            if not (np.isfinite(vol20[j]) and np.isfinite(atr20[j]) and
                    np.isfinite(atr5[j]) and atr20[j] > 0):
                continue
            vr = float(v[j] / vol20[j])
            trr = float(tr[j] / atr20[j])
            a5r = float(atr5[j] / atr20[j])
            pass3 = bool(vr <= VOLR and trr <= TRR and a5r <= ATR5R)
            mid = (k0 + j) // 2
            amp1, amp2 = amp(h, l, c, k0, mid), amp(h, l, c, mid, j)
            box_shrink = float(amp2 / amp1) if (np.isfinite(amp1) and
                                                np.isfinite(amp2) and amp1 > 0) else np.nan
            pass_box = bool(np.isfinite(box_shrink) and box_shrink <= BOX_SHRINK)
            atr_shrink = float(atr5[j] / atr5[k0 + 5]) \
                if (k0 + 5 < j and np.isfinite(atr5[k0 + 5]) and atr5[k0 + 5] > 0) else np.nan
            o = d66.outcome(adj, j, E, float(L0), H=H)
            if o is None:
                continue
            peak = float(h[i:k0 + 1].max())
            rows.append(dict(
                sym=sym, mkt=mkt, d0=str(d[i])[:10], d1=str(d[j])[:10],
                d1_idx=int(j), nrl_k=int(k0), hl1_k=int(k1), hl2_k=int(k2),
                pivot=float(P), close_t0=float(c[i]),
                nrl=float(L0), hl1=float(L1), hl2=float(L2),
                entry=float(E), stop=float(L0), width=float((E - L0) / E),
                days_wait=int(j - i), low_span=int(k2 - k0),
                case=int(1 if L0 > P else 2),
                above_pivot_at_entry=bool(E > P),
                pivot_gap=float(E / P - 1), nrl_gap=float(L0 / P - 1),
                pull_depth=float(L0 / peak - 1) if peak > 0 else np.nan,
                hl2_vs_nrl=float(L2 / L0 - 1),
                vol_ratio=vr, tr_ratio=trr, atr5_ratio=a5r,
                amp1=float(amp1) if np.isfinite(amp1) else np.nan,
                amp2=float(amp2) if np.isfinite(amp2) else np.nan,
                box_shrink=box_shrink, atr_shrink=atr_shrink,
                pass3=pass3, pass_box=pass_box,
                pass_main=bool(pass3 and pass_box),
                run60=float(c[i] / c[i - 60] - 1), run20=float(c[i] / c[i - 20] - 1),
                chase_mfe20=float(h[i + 1:i + 1 + H][:20].max() / c[i] - 1)
                if len(h[i + 1:i + 1 + H]) >= 20 else np.nan,
                **o))
        return dict(rows=rows, n_breakout=int(breakout.sum()))
    except Exception as e:
        return dict(error='%s %s: %s' % (sym, type(e).__name__, e))


def scan(limit=0):
    fs = d50.file_list()
    if limit:
        fs = fs[:limit]
    print('[d68] 股票文件 %d 只' % len(fs), flush=True)
    rows, errs, nbo = [], [], 0
    with ProcessPoolExecutor(max_workers=8) as ex:
        for k, r in enumerate(ex.map(scan_one, fs, chunksize=16), 1):
            if r is None:
                continue
            if 'error' in r:
                errs.append(r['error'])
                continue
            rows.extend(r['rows'])
            nbo += r['n_breakout']
            if k % 1000 == 0:
                print('[d68] 进度 %d/%d  结构 %d' % (k, len(fs), len(rows)), flush=True)
    df = pd.DataFrame(rows)
    meta = dict(stocks=len(fs), breakout_events=nbo, structure_rows=int(len(df)),
                errors=errs[:20], error_count=len(errs),
                params=dict(L=L, W=W, H=H, r=R, gap=GAP, VOLR=VOLR,
                            TRR=TRR, ATR5R=ATR5R, BOX_SHRINK=BOX_SHRINK))
    print('[d68] %s' % json.dumps({k: v for k, v in meta.items() if k != 'errors'},
                                 ensure_ascii=False), flush=True)
    return df, meta


# ---------------- 统计（全部对已有行做事后筛选，不重扫） ----------------

def metrics(g):
    if not len(g):
        return dict(n=0)
    return dict(n=int(len(g)),
                hit10=round(float(100 * (g.mfe20 >= .10).mean()), 2),
                mfe20_med=round(float(100 * g.mfe20.median()), 2),
                r_trail=round(float(g.r_trail.mean()), 4),
                stopped=round(float(100 * (g.r_stop <= -1 + 1e-6).mean()), 2),
                width=round(float(g.width.median()), 4),
                hold=round(float(g.hold.median()), 1),
                case1=int((g.case == 1).sum()), case2=int((g.case == 2).sum()))


def analyse(d, meta):
    base = d
    loose = d[d.pass3]
    main = d[d.pass_main]
    res = dict(meta=meta,
               modes={'NRL+2HL（无压缩）': metrics(base),
                      '仅三条压缩（照以前）': metrics(loose),
                      '仅盘整箱体收缩': metrics(d[d.box_shrink <= BOX_SHRINK]),
                      '三条压缩+盘整箱体收缩（主口径）': metrics(main)})
    res['groups'] = {}
    for name, g in [('情况一 NRL>前高', main[main.case == 1]),
                    ('情况二·已站回前高', main[(main.case == 2) & main.above_pivot_at_entry]),
                    ('情况二·仍在前高下', main[(main.case == 2) & ~main.above_pivot_at_entry])]:
        res['groups'][name] = metrics(g)
    # 阈值敏感度（单因子，全部基于全量 d 构造布尔掩码，避免索引不对齐）
    def mk(vr=VOLR, trr=TRR, a5=ATR5R, box=BOX_SHRINK):
        return ((d.vol_ratio <= vr) & (d.tr_ratio <= trr) &
                (d.atr5_ratio <= a5) & (d.box_shrink <= box)).fillna(False)

    sens = {
        'VOLR 0.65': metrics(d[mk(vr=.65)]),
        'VOLR 0.85': metrics(d[mk(vr=.85)]),
        'TRR 0.60': metrics(d[mk(trr=.60)]),
        'TRR 0.80': metrics(d[mk(trr=.80)]),
        'ATR5R 0.75': metrics(d[mk(a5=.75)]),
        'ATR5R 0.95': metrics(d[mk(a5=.95)]),
        '箱体收缩 0.80': metrics(d[mk(box=.80)]),
        '箱体收缩 1.00': metrics(d[mk(box=1.00)]),
        '盘整 W<=25': metrics(d[mk() & ((d.hl2_k - d.nrl_k) <= 22)]),
    }
    res['sensitivity'] = sens
    # 现行 / 随机基准（只读引用，不重算）
    res['benchmark'] = dict(current_strict=2181, current_hit10=42.32,
                            current_r=0.1202, random_hit10=41.40,
                            d66_structure=40437, d66_hit10=46.8)
    return res


def make_fig(d, res):
    fig, ax = plt.subplots(figsize=(9, 4.6))
    names = ['首破事件', 'NRL+2HL', '三条压缩', '主口径(含箱体收缩)']
    vals = [res['meta']['breakout_events'], res['meta']['structure_rows'],
            res['modes']['仅三条压缩（照以前）']['n'],
            res['modes']['三条压缩+盘整箱体收缩（主口径）']['n']]
    bars = ax.bar(names, vals, color=['#c9d4e8', '#7fa4e8', '#4b8bf5', '#2f6fd0'])
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v * 1.02, '{:,}'.format(v),
                ha='center', fontsize=9)
    ax.set_yscale('log')
    ax.set_ylabel('笔数（对数轴）')
    ax.set_title('按用户 15:46 定义重扫：从首破到「干净形态」的漏斗', fontsize=12)
    ax.grid(alpha=.2, axis='y')
    fig.tight_layout()
    os.makedirs(os.path.dirname(OUT_PNG), exist_ok=True)
    fig.savefig(OUT_PNG, dpi=150, facecolor='white')
    plt.close(fig)


def md_table(rows, header):
    a = ['| ' + ' | '.join(header) + ' |',
         '|' + '|'.join(['---'] * len(header)) + '|']
    a += ['| ' + ' | '.join(map(str, r)) + ' |' for r in rows]
    return '\n'.join(a)


def make_md(res):
    A = []
    A.append('# NRL + 两个 higher lows + 波动收缩（按 15:46 重新定义）')
    A.append('')
    A.append('> 2026-11-12 · 只读研究。**不进口径、不升硬过滤、不筛候选、不动 Word**；'
             '默认 2,181 笔 / 42.3% / R 0.1202 / 名单变化 0。')
    A.append('')
    A.append('## 1. 定义（「以前」具体指哪些）')
    A.append('')
    A.append('| 环节 | 本轮实现 | 与现行每日流程的关系 |')
    A.append('|---|---|---|')
    A.append('| T0 前高突破 | `prior_high[i]=max(h[i-60..i-1])`，收盘首破 | **完全沿用** d50 / d57 |')
    A.append('| NRL | 突破后第一个分形低点（r=2，右侧确认），且低于 T0 收盘 | 用户新定义；现行 `l[j]<P: break` 会排除 NRL≤P 的情况二 |')
    A.append('| 盘整 higher lows | NRL 之后两个严格抬高的分形低点，间隔 ≥3 根，40 根窗内 | 用户新定义 |')
    A.append('| 波动率压缩 | 进场日 `v/vol20 ≤ 0.75`、`TR/ATR20 ≤ 0.70`、`ATR5/ATR20 ≤ 0.85` 三条同时 | **完全沿用** Word 条件 ③④⑤（d50.VOLR / TRR / ATR5R） |')
    A.append('| 波动收缩 | 盘整后半段箱体振幅 / 前半段 ≤ 0.90 | 本轮新增，用来把「形态匹配不够干净」收紧 |')
    A.append('| 进场 | 第 2 个 higher low 的确认日收盘 | 防未来函数 |')
    A.append('| 止损 | **NRL**（不是前高 P） | 用户新定义 |')
    A.append('')
    A.append('**明确不套**的四条：`width=(E−P)/E ∈ [3%,5%)`、`E>P` 站上前高、'
             '`E<T0收盘` 真回踩、`l[j]<P` 即作废 —— 这四条都绑死在前高止损上，'
             '而新版止损锚点是 NRL 且允许 shakeout。另外**不套** VCP「突破前 base 三重收缩」，'
             '本轮收缩发生在**突破后的盘整期**。')
    A.append('')
    A.append('## 2. 全量漏斗')
    A.append('')
    m = res['meta']
    A.append('全市场 **{:,} 只** / **{:,}** 个首破事件 / **{:,}** 笔 NRL+2HL 结构 / '
             '错误 **{}**。'.format(m['stocks'], m['breakout_events'],
                                   m['structure_rows'], m['error_count']))
    A.append('')
    A.append(md_table([(k, '{:,}'.format(v['n']), '%.2f%%' % v.get('hit10', float('nan')),
                        '%.4f' % v.get('r_trail', float('nan')),
                        '%.2f%%' % (100 * v.get('width', float('nan'))),
                        v.get('case1', 0), v.get('case2', 0))
                       for k, v in res['modes'].items()],
                      ['口径', '笔数', '20日≥10%', 'R', '止损宽中位', '情况一', '情况二']))
    A.append('')
    A.append('参照：现行严格信号 2,181 笔 / 42.32% / R 0.1202；随机起点 41.40%；'
             'd66 无压缩结构 40,437 笔 / 46.8%。')
    A.append('')
    A.append('「波动率压缩**或者**波动收缩」两种读法都列了：`仅三条压缩` = 照以前的 '
             '③④⑤ 截面阈值；`仅盘整箱体收缩` = 只用盘整后半段箱体收敛；'
             '`主口径` = 两者都满足（最贴合草图，10 张案例图全部来自这一档）。')
    A.append('')
    A.append('## 3. 主口径按两种情况分组')
    A.append('')
    A.append(md_table([(k, v.get('n', 0), '%.2f%%' % v.get('hit10', float('nan')),
                        '%.4f' % v.get('r_trail', float('nan')),
                        '%.1f%%' % v.get('stopped', float('nan')),
                        '%.2f%%' % (100 * v.get('width', float('nan'))))
                       for k, v in res['groups'].items()],
                      ['分组', '笔数', '20日≥10%', 'R', '止损率', '止损宽']))
    A.append('')
    A.append('## 4. 阈值敏感度（单因子，事后筛选，不重扫）')
    A.append('')
    A.append(md_table([(k, '{:,}'.format(v.get('n', 0)),
                        '%.2f%%' % v.get('hit10', float('nan')),
                        '%.4f' % v.get('r_trail', float('nan')))
                       for k, v in res['sensitivity'].items()],
                      ['扰动', '笔数', '20日≥10%', 'R']))
    A.append('')
    A.append('## 5. 代价表与处置')
    A.append('')
    A.append('| 项 | 数值 |')
    A.append('|---|---|')
    A.append('| 严格信号 | 2,181 笔（未变） |')
    A.append('| 20 日 ≥10% | 0.4232（未变） |')
    A.append('| 移动止盈 R | 0.1202（未变） |')
    A.append('| 11-9 名单 | 85 候选 · 12 列示 · 0 完全确认（未变） |')
    A.append('| 样本砍减 / 名单变化 | 0 / 0 |')
    A.append('')
    A.append('止损仍为 NRL 时，宽度与「3–5% 窄止损」母题的冲突见 `NRL_STOP.md`；'
             '本轮只是按用户新定义把形态收紧并出图核对，不把任何条件升级为硬过滤。'
             '10 张案例图见 `NRL_CONTRACTION_CASES.md` / `.html`。')
    A.append('')
    A.append('## 6. 关键发现（如实，不替结论挑方向）')
    A.append('')
    mo = res['modes']
    bs, th, bx, mn = (mo['NRL+2HL（无压缩）'], mo['仅三条压缩（照以前）'],
                      mo['仅盘整箱体收缩'], mo['三条压缩+盘整箱体收缩（主口径）'])
    A.append('1. **形态更干净了，但涨幅没有增量**：主口径 %s 笔 / 20 日 ≥10%% **%.2f%%**，'
             '低于无压缩 %.2f%%、现行严格信号 42.32%%，与随机起点 41.40%% 基本持平；'
             'R %.4f 也低于无压缩 %.4f。'
             % ('{:,}'.format(mn['n']), mn['hit10'], bs['hit10'],
                mn['r_trail'], bs['r_trail']))
    A.append('2. **砍样本主要来自三条压缩阈值**：40,437 → %s（仅三条）/ %s（仅箱体收缩）/ '
             '%s（两者）。箱体收缩单独并不苛严。'
             % ('{:,}'.format(th['n']), '{:,}'.format(bx['n']), '{:,}'.format(mn['n'])))
    A.append('3. **止损率反而升高**：%.1f%% → %.1f%%，因为压缩条件把止损宽度中位从 %.1f%% '
             '压到 %.1f%%，更容易被扫掉（不是形态更好，是止损更窄）。'
             % (bs['stopped'], mn['stopped'], 100 * bs['width'], 100 * mn['width']))
    g2 = res['groups']['情况二·已站回前高']
    A.append('4. **「情况二·已站回前高」的优势在压缩口径下消失**：%s 笔 / %.2f%% / R %.4f。'
             '与 d66 无压缩口径（47.3%%）**样本定义不同、不可直接比较**；'
             '因此上一轮留的「只读 Word 标签」待拍板项需重新评估，本轮不动。'
             % ('{:,}'.format(g2['n']), g2['hit10'], g2['r_trail']))
    s = res['sensitivity']
    A.append('5. **越收缩越好不成立**：ATR5/ATR20 阈值放宽到 0.95 反而 hit10 %.2f%%、'
             '收紧到 0.75 降到 %.2f%%；与 Kova 复核里 `box60` 越宽命中率越高的方向一致。'
             % (s['ATR5R 0.95']['hit10'], s['ATR5R 0.75']['hit10']))
    A.append('')
    A.append('> 以上均为条件筛选下的相关观察，不是因果结论。母题仍是「带止损的观察窗口」，'
             '压缩条件在这里的作用是**让形态可辨认**，不是提高胜率。')
    with open(OUT_MD, 'w', encoding='utf-8') as f:
        f.write('\n'.join(A) + '\n')


# ---------------- 案例 ----------------

def name_map():
    f = os.path.join(FIX, 'names_cache.json')
    return json.load(open(f, encoding='utf-8')) if os.path.exists(f) else {}


def label_of(r):
    if r['case'] == 1:
        return '情况一 NRL>前高'
    return '情况二·已站回前高' if r['above_pivot_at_entry'] else '情况二·仍在前高下'


def pick_cases(d):
    pool = d[d.pass_main].copy()
    pool['grp'] = pool.apply(label_of, axis=1)
    pool = pool[(pool.pull_depth > -0.22) & (pool.pull_depth < -0.035) &
                (pool.hl2_vs_nrl > 0.02) & (pool.hl2_vs_nrl < 0.18) &
                (pool.low_span >= 8) & (pool.low_span <= 30) &
                (pool.days_wait >= 8) & (pool.days_wait <= 38) &
                (pool.width > 0.04) & (pool.width < 0.28) &
                (pool.d0 >= '2016-01-01') &
                (pool.run60 <= 0.70) & (pool.run20 <= 0.40) &
                (~pool['sym'].astype(str).isin(EXCLUDE))]
    rng = np.random.default_rng(SEED)
    pool = pool.iloc[rng.permutation(len(pool))].reset_index(drop=True)
    files = {(mkt, sym): fp for mkt, sym, fp in d50.file_list()}
    names, cache, picks, used = name_map(), {}, [], set()
    for grp, _, quotas in QUOTA:
        for want, need in quotas:
            got = 0
            for _, r in pool[pool.grp == grp].iterrows():
                if got >= need:
                    break
                if r['sym'] in used:
                    continue
                if want == 'win' and not (r['mfe20'] >= .10 and r['r_trail'] > 0):
                    continue
                if want == 'lose' and not (r['r_trail'] < -.5 and r['mfe20'] < .10):
                    continue
                key = (r['mkt'], str(r['sym']))
                if key not in cache:
                    cache[key] = load_one(key, files.get(key))
                info = cache[key]
                if info is None:
                    continue
                m, adj, dates = info
                j, k0 = int(r['d1_idx']), int(r['nrl_k'])
                pos = {str(x)[:10]: t for t, x in enumerate(dates)}
                i = pos.get(r['d0'])
                if i is None:
                    continue
                k0 = int(r['nrl_k'])
                # 形态可读性：NRL 必须是盘整区最低（higher lows 名副其实）；
                # T0→NRL 回落段不出现跌停级单日暴跌（排除 A 杀崩盘型案例）。
                if float(adj['l'][k0:j + 1].min()) < r['nrl'] * (1 - 1e-9):
                    continue
                seg = adj['c'][i + 1:k0 + 1] / adj['c'][i:k0] - 1
                if len(seg) and float(np.min(seg)) < -0.095:
                    continue
                q = adj['c'][j] / float(m['close_raw'].iloc[j])
                w0, w1 = max(0, i - 28), min(len(adj['c']) - 1, j + 32)
                qq = adj['c'][w0:w1 + 1] / m['close_raw'].to_numpy()[w0:w1 + 1]
                if not np.allclose(qq, q, rtol=1e-6):
                    continue
                picks.append(dict(row=r.to_dict(), grp=grp, oc=want, q=q,
                                  i=i, j=j, w0=w0, w1=w1,
                                  m=m, adj=adj, dates=dates,
                                  name=names.get(str(r['sym']), '')))
                used.add(r['sym'])
                got += 1
            if got < need:
                print('[d68] WARN 配额不足 %s/%s: %d/%d' % (grp, want, got, need))
    return picks


def load_one(key, fp):
    if fp is None:
        return None
    mkt, sym = key
    m = d50.load_raw(mkt, sym, fp)
    if m is None or len(m) < 200:
        return None
    adj, _ = d50.build_adj(m)
    return m, adj, m['d'].to_numpy()


def compress_series(adj):
    tr, atr20, atr5, vol20 = indicators(adj)
    safe = lambda a, b: np.divide(a, b, out=np.full_like(a, np.nan, dtype=float), where=b > 0)
    return safe(tr, atr20), safe(atr5, atr20), safe(adj['v'], vol20)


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
            3, 1, figsize=(10.6, 6.7), sharex=True,
            gridspec_kw={'height_ratios': [3.2, .85, 1.0]})
        own = True
    else:
        own = False

    for k in x:
        col = UP if c[k] >= o[k] else DN
        ax.plot([k, k], [l[k], h[k]], color=col, lw=.7, zorder=2)
        ax.add_patch(Rectangle((k - .34, min(o[k], c[k])), .68,
                               max(abs(c[k] - o[k]), (h[k] - l[k]) * .012),
                               facecolor=col, edgecolor=col, zorder=3))
    # 盘整区（NRL → 进场）淡蓝；进场后 20 日淡黄
    ax.axvspan(ks[0], j, color=BLUE, alpha=.065, zorder=0)
    ax.axvspan(j, min(j + 20, w1), color='#f2c14e', alpha=.10, zorder=0)
    ax.axhline(P, color=ORANGE, ls='--', lw=1.3, zorder=4, label='前高 P %.2f' % P)
    ax.axhline(NRL, color=RED, ls='-', lw=1.7, zorder=4, label='NRL 止损 %.2f' % NRL)
    ax.axhline(E, color=GREY, ls=':', lw=1.1, zorder=4, label='进场 %.2f' % E)
    ax.axvline(i, color=PURPLE, ls='-.', lw=1.1, zorder=4, label='T0 突破')
    ax.plot(ks, ls, color=BLUE, lw=1.4, ls='--', marker='o', ms=5.5,
            zorder=6, label='two higher lows')
    for k, y, t in zip(ks, ls, ['NRL', 'HL1', 'HL2']):
        ax.annotate(t, (k, y), xytext=(3, -15 if t == 'NRL' else 7),
                    textcoords='offset points', fontsize=8,
                    color=RED if t == 'NRL' else BLUE, fontweight='bold' if t == 'NRL' else 'normal')
    ax.plot(j, E, marker='^', ms=11, color='#1f6f4a', zorder=8)
    ax.annotate('Entry', (j, E), xytext=(5, 12), textcoords='offset points',
                fontsize=8.5, color='#1f6f4a', fontweight='bold')
    ax.text((ks[0] + j) / 2, .965, '盘整 / 波动收缩区',
            transform=ax.get_xaxis_transform(), ha='center', va='top',
            fontsize=7.5, color=BLUE)
    ax.text(j + 10, .965, '进场后 20 日', transform=ax.get_xaxis_transform(),
            ha='center', va='top', fontsize=7.5, color='#a07c1f')
    head = ('%s %s' % (r['sym'], p['name'])).strip()
    ax.set_title('%s ｜ %s ｜ T0 %s → 进场 %s\n'
                 'NRL %s前高 %.1f%% · 止损宽 %.1f%% · 量 %.2f / TR %.2f / ATR5 %.2f / 箱体收缩 %.2f\n'
                 '20日最高 %+.1f%% · R %+.2f'
                 % (head, p['grp'], r['d0'], r['d1'],
                    '高于' if r['case'] == 1 else '低于', 100 * abs(r['nrl_gap']),
                    100 * r['width'], r['vol_ratio'], r['tr_ratio'],
                    r['atr5_ratio'], r['box_shrink'],
                    100 * r['mfe20'], r['r_trail']),
                 fontsize=9.4 if not compact else 8.0, pad=5)
    ax.set_ylabel('真实价', fontsize=8)
    ax.legend(loc='upper left', fontsize=6.8 if not compact else 5.8,
              ncol=2, framealpha=.9)
    ax.grid(alpha=.16, lw=.5)
    ax.set_xlim(w0 - .8, w1 + .8)

    vmax = max(float(np.nanmax(v[x])), 1)
    vol20 = pd.Series(v).rolling(20).mean().to_numpy()
    axv.bar(x, v[x] / vmax, color=[UP if c[k] >= o[k] else DN for k in x], width=.66)
    axv.plot(x, vol20[x] / vmax, color=PURPLE, lw=1.0)
    axv.set_ylabel('相对量', fontsize=7.5)
    axv.grid(alpha=.16, lw=.5)

    trr, a5r, vr = compress_series(adj)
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
        fig.subplots_adjust(left=.085, right=.985, top=.84, bottom=.08, hspace=.08)
        return fig


def note_of(p):
    r = p['row']
    if r['case'] == 1:
        s = 'NRL 高于前高，浅回踩；'
    elif r['above_pivot_at_entry']:
        s = 'NRL 跌破前高（shakeout），两个抬高底把价格重新推上前高才进场；'
    else:
        s = 'NRL 与前高都低于/接近进场价，前高在物理上不能当止损，只能挂 NRL；'
    s += ('盘整后半段箱体是前半段的 %.2f 倍，进场日量 %.2f / TR %.2f / ATR5 %.2f '
          '（三条阈值 0.75 / 0.70 / 0.85 全过）。' %
          (r['box_shrink'], r['vol_ratio'], r['tr_ratio'], r['atr5_ratio']))
    s += ('进场后 20 日最高 %+.1f%%，%s +10%%；R %+.2f。' %
          (100 * r['mfe20'], '达到' if r['mfe20'] >= .10 else '没到', r['r_trail']))
    return s


def write_cases_md(picks, res):
    A = []
    A.append('# 10 个「干净形态」K 线案例 · NRL + 两个 higher lows + 波动收缩')
    A.append('')
    A.append('> 2026-11-12 · 按用户 15:46 重新定义出的图，**只读**。'
             '统计与定义见 `NRL_CONTRACTION.md`；默认口径 / 名单 / Word 未改。')
    A.append('')
    A.append('**看图**：橙虚线 = 60 根 bar 前高 P；**红实线 = NRL 止损**；'
             '蓝虚线三点 = NRL → HL1 → HL2（两个 higher lows）；绿三角 = 第二个 HL 确认日收盘进场；'
             '淡蓝带 = 盘整/波动收缩区，淡黄带 = 进场后 20 日；第三栏是现行 Word 的三条压缩指标与阈值线。'
             '真实可成交价，红涨绿跌。')
    A.append('')
    A.append('抽样：主口径（`pass_main`，三条压缩 + 箱体收缩 ≤0.90）里按三组 3/4/3 分层 + '
             '赢输配额 + 固定种子 `20261112` + 几何可读过滤（回落 −22%~−3.5%、'
             'HL2 高于 NRL 2%~18%、平台 8–30 根、等待 8–38 根、止损宽 4%~28%、'
             '2016 年后、窗口内无公司行动、**NRL 必须是盘整区最低**、'
             'T0→NRL 回落段无跌停级暴跌）；排除 603499 / 600759 与 '
             'T0 前 60 根 >70% / 前 20 根 >40% 的加速末端。'
             '这些只作用于「挑图」，不改统计口径。赢/输是配额指定，'
             '**不要从 10 张图读胜率**。')
    A.append('')
    A.append('| # | 代码 | T0 | 进场 | 情况 | 量/20 | TR/ATR20 | ATR5/ATR20 | 箱体收缩 | 止损宽 | 20日最高 | R |')
    A.append('|---|---|---|---|---|---|---|---|---|---|---|---|')
    for n, p in enumerate(picks, 1):
        r = p['row']
        A.append('| %02d | %s | %s | %s | %s | %.2f | %.2f | %.2f | %.2f | %.1f%% | %+.1f%% | %+.2f |'
                 % (n, r['sym'], r['d0'], r['d1'], p['grp'],
                    r['vol_ratio'], r['tr_ratio'], r['atr5_ratio'], r['box_shrink'],
                    100 * r['width'], 100 * r['mfe20'], r['r_trail']))
    A.append('')
    A.append('## 逐案')
    A.append('')
    for n, p in enumerate(picks, 1):
        A.append('### %02d · %s · %s · %s' %
                 (n, p['row']['sym'], p['grp'], '达标' if p['oc'] == 'win' else '未达标/亏损'))
        A.append('')
        A.append('![case %02d](figs/nrl_contraction_cases/case_%02d.png)' % (n, n))
        A.append('')
        A.append(note_of(p))
        A.append('')
    A.append('总览：`figs/nrl_contraction_cases_overview.png`；单页画廊：`NRL_CONTRACTION_CASES.html`。')
    with open(CASES_MD, 'w', encoding='utf-8') as f:
        f.write('\n'.join(A) + '\n')


def write_cases_html(picks):
    cards = []
    for n, p in enumerate(picks, 1):
        b64 = base64.b64encode(open(os.path.join(CASEDIR, 'case_%02d.png' % n), 'rb').read()).decode('ascii')
        r = p['row']
        head = ('%s %s' % (r['sym'], html_mod.escape(p['name']))).strip()
        cards.append('''
<section class="card">
  <h2>%02d · %s <span class="tag">%s</span> <span class="tag %s">%s</span></h2>
  <div class="meta">T0 %s → 进场 %s ｜ 量 %.2f / TR %.2f / ATR5 %.2f ｜
      箱体收缩 <b>%.2f</b> ｜ 止损宽 %.1f%% ｜ 20日最高 <b>%+.1f%%</b> ｜ R <b>%+.2f</b></div>
  <img src="data:image/png;base64,%s" alt="case %02d">
  <p class="note">%s</p>
</section>''' % (n, head, p['grp'], 'ok' if p['oc'] == 'win' else 'bad',
                 '达标' if p['oc'] == 'win' else '未达标/亏损',
                 r['d0'], r['d1'], r['vol_ratio'], r['tr_ratio'], r['atr5_ratio'],
                 r['box_shrink'], 100 * r['width'], 100 * r['mfe20'], r['r_trail'],
                 b64, n, html_mod.escape(note_of(p)).replace('**', '')))
    doc = '''<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>10 个干净形态 · NRL + higher lows + 波动收缩</title>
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
.meta{color:var(--sub);font-size:12.5px;margin-bottom:8px}.meta b{color:var(--txt)}
.card img{width:100%;display:block;border:1px solid #f0f1f3;border-radius:8px}
.note{font-size:13.5px;margin:10px 2px 0;color:#374151}
.foot{color:var(--sub);font-size:13px;border-top:1px solid var(--line);
margin-top:24px;padding-top:14px}
</style></head><body><div class="wrap">
<h1>10 个「干净形态」K 线案例</h1>
<div class="sub">2026-11-12 · 按 15:46 重新定义：60 根 bar 前高突破 → NRL → 两个 higher lows → 波动率压缩 / 波动收缩 → 进场 → NRL 止损</div>
<div class="legend"><b>看图方法</b>：橙虚线 = 前高 P；
<span style="color:#c0392b"><b>红实线 = NRL 止损</b></span>；
蓝虚线三点 = NRL → HL1 → HL2；绿三角 = 第二个抬高底确认日收盘进场；
淡蓝带 = 盘整 / 波动收缩区，淡黄带 = 进场后 20 日；第三栏 = 现行三条压缩指标与阈值线。</div>
<!--CARDS-->
<div class="foot">抽样：三组分层 + 赢输配额 + 固定随机种子 + 几何可读过滤（含「NRL 必须是盘整区最低」、回落不过深、T0→NRL 无跌停级暴跌），全部通过三条压缩阈值与箱体收缩 ≤0.90；
排除 603499 / 600759 与 T0 前加速末端。这些只作用于挑图，不改统计口径。赢/输是配额指定，<b>不要从 10 张图读胜率</b>。
处置：不进口径、不升硬过滤、不筛候选、不动 Word。</div>
</div></body></html>'''.replace('<!--CARDS-->', '\n'.join(cards))
    with open(CASES_HTML, 'w', encoding='utf-8') as f:
        f.write(doc)


def make_cases(d, res):
    os.makedirs(CASEDIR, exist_ok=True)
    picks = pick_cases(d)
    print('[d68] picked', len(picks), 'cases')
    for n, p in enumerate(picks, 1):
        print('  %02d %s %s %s %s' % (n, p['row']['sym'], p['row']['d0'], p['grp'], p['oc']))
        fig = draw_case(p)
        fig.savefig(os.path.join(CASEDIR, 'case_%02d.png' % n), dpi=140, facecolor='white')
        plt.close(fig)
    fig = plt.figure(figsize=(19, 27))
    gs = fig.add_gridspec(5, 2, left=.045, right=.99, top=.968, bottom=.02,
                          hspace=.34, wspace=.10)
    for n, p in enumerate(picks, 1):
        cell = gs[(n - 1) // 2, (n - 1) % 2].subgridspec(
            3, 1, height_ratios=[3.2, .85, 1.0], hspace=.06)
        ax = fig.add_subplot(cell[0])
        axv = fig.add_subplot(cell[1], sharex=ax)
        axc = fig.add_subplot(cell[2], sharex=ax)
        draw_case(p, ax=ax, axv=axv, axc=axc, compact=True)
    fig.suptitle('NRL + 两个 higher lows + 波动收缩 · 10 个干净形态（只读核对；赢/输为配额指定）',
                 fontsize=17, y=.995)
    fig.savefig(OVERVIEW, dpi=105, facecolor='white')
    plt.close(fig)
    write_cases_md(picks, res)
    write_cases_html(picks)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--report-only', action='store_true')
    ap.add_argument('--cases-only', action='store_true')
    a = ap.parse_args()
    if a.cases_only:
        d = pd.read_parquet(OUT_PQ)
        res = json.load(open(OUT_JSON, encoding='utf-8'))['res']
        make_cases(d, res)
        return
    if a.report_only:
        d = pd.read_parquet(OUT_PQ)
        res = json.load(open(OUT_JSON, encoding='utf-8'))['res']
    else:
        d, meta = scan(a.limit)
        if len(d):
            d.to_parquet(OUT_PQ, index=False)
        res = analyse(d, meta)
        with open(OUT_JSON, 'w', encoding='utf-8') as f:
            json.dump(dict(res=res), f, ensure_ascii=False, indent=2, default=str)
    make_md(res)
    make_fig(d, res)
    make_cases(d, res)
    print('[d68] wrote', OUT_PQ, OUT_JSON, OUT_MD, OUT_PNG, CASES_MD, CASES_HTML,
          OVERVIEW, CASEDIR)


if __name__ == '__main__':
    main()
