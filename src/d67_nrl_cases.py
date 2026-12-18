# -*- coding: utf-8 -*-
"""d67_nrl_cases.py — NRL 形态「十个 K 线案例」只读出图（2026-11-12）

用户 2026-11-12 11:09：「你别算那么多，给我十个 K 线案例看看理解的对不对」。

本脚本**不做任何新统计、不改任何口径**：直接读 d66 已跑出的
`00_fix/nrl_stop.parquet`（40,437 笔 MAIN 结构），按三种情况分层抽 10 笔，
回首破事件池把真实 K 线画出来，用来目视核对 image5 概念草图：
    T0 突破前高 → 回落首低 NRL（红线 = 止损） → higher lows 抬升 →
    第 2 个 higher low 进场（▲） → 止损挂 NRL。

抽样规则（写进报告，避免「专挑漂亮图」的误会）：
  - 三组分层配额：情况一 3 / 情况二·已站回前高 4 / 情况二·仍在前高下 3；
  - 每组按「赢 / 输」配额（赢 = 20 日最高 >= +10%，输 = 移动止盈 R < -0.5）；
  - 固定随机种子 20261112 + 几何可读性过滤（回落深度 / higher lows 幅度 /
    平台跨度 / 等待根数 / 止损宽度）；
  - 排除用户点名的 603499 / 600759，排除 T0 前 60 根涨幅 >90% 或
    前 20 根涨幅 >50% 的「大涨后加速末端」；
  - 每只股票最多 1 例，2016 年以后，且窗口内无公司行动（真实价坐标恒定）。

价格坐标：d50.build_adj 的 adj 在无公司行动窗口内 = 真实价 × 常数 q，
图上统一换算回**真实可成交价**，与看盘一致；所有水平线同尺度。

输出（全在 00_fix 下）：
  figs/nrl_cases/case_01..10.png · figs/nrl_cases_overview.png
  NRL_CASES.md · NRL_CASES.html（自包含，图片内嵌 base64）
"""
import os
import sys
import json
import base64
import html as html_mod
import numpy as np
import pandas as pd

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
PQ = os.path.join(FIX, 'nrl_stop.parquet')
CASEDIR = os.path.join(FIX, 'figs', 'nrl_cases')
OVERVIEW = os.path.join(FIX, 'figs', 'nrl_cases_overview.png')
MD = os.path.join(FIX, 'NRL_CASES.md')
HTML = os.path.join(FIX, 'NRL_CASES.html')

SEED = 20261112
EXCLUDE = {'603499', '600759'}
UP, DN = '#d64545', '#2e9e6b'          # 中国习惯：红涨绿跌
BLUE, ORANGE, RED, GREY, PURPLE = '#4b8bf5', '#e8a13a', '#c0392b', '#8b98ab', '#7a6cf0'

# 组名 -> (目标笔数, [(赢/输标签, 笔数), ...])
QUOTA = [
    ('情况一 NRL>前高', 3, [('win', 2), ('lose', 1)]),
    ('情况二·已站回前高', 4, [('win', 2), ('lose', 2)]),
    ('情况二·仍在前高下', 3, [('win', 1), ('lose', 2)]),
]


def name_map():
    f = os.path.join(FIX, 'names_cache.json')
    d = {}
    if os.path.exists(f):
        with open(f, encoding='utf-8') as fp:
            d = json.load(fp)
    return d


def geom_ok(d):
    """几何可读性过滤：只想看清草图结构，不做统计筛选。"""
    return (d[(d.pull_depth > -0.30) & (d.pull_depth < -0.035) &
              (d.hl2_vs_nrl > 0.02) & (d.hl2_vs_nrl < 0.24) &
              (d.low_span >= 8) & (d.low_span <= 30) &
              (d.days_wait >= 8) & (d.days_wait <= 38) &
              (d.width > 0.04) & (d.width < 0.28) &
              (d.d0 >= '2016-01-01') &
              (~d['sym'].astype(str).isin(EXCLUDE))].copy())


def label_of(r):
    if r['case'] == 1:
        return '情况一 NRL>前高'
    return '情况二·已站回前高' if r['above_pivot_at_entry'] else '情况二·仍在前高下'


def outcome_label(r):
    return 'win' if r['mfe20'] >= 0.10 else 'lose'


def pick_cases():
    d = pd.read_parquet(PQ)
    d = d[d.variant == 'MAIN'].copy()
    d['grp'] = d.apply(label_of, axis=1)
    d['oc'] = d.apply(outcome_label, axis=1)
    d = geom_ok(d)
    rng = np.random.default_rng(SEED)
    d = d.iloc[rng.permutation(len(d))].reset_index(drop=True)

    files = {(mkt, sym): fp for mkt, sym, fp in d50.file_list()}
    cache = {}
    picked, used_sym = [], set()

    for grp, _, quotas in QUOTA:
        for want, need in quotas:
            got = 0
            for _, r in d[d.grp == grp].iterrows():
                if got >= need:
                    break
                if r['sym'] in used_sym:
                    continue
                if want == 'win' and not (r['mfe20'] >= 0.10 and r['r_trail'] > 0):
                    continue
                if want == 'lose' and not (r['r_trail'] < -0.5 and r['mfe20'] < 0.10):
                    continue
                key = (r['mkt'], str(r['sym']))
                if key not in cache:
                    cache[key] = load_one(key, files.get(key))
                info = cache[key]
                if info is None:
                    continue
                m, adj, dates, pos = info
                i = pos.get(r['d0'])
                j = int(r['d1_idx'])
                if i is None or i < 60 or j >= len(adj['c']):
                    continue
                # 排除「大涨后加速末端」型案例（用户点名 603499 / 600759 判错）
                c = adj['c']
                run60 = c[i] / c[i - 60] - 1
                run20 = c[i] / c[i - 20] - 1
                if run60 > 0.90 or run20 > 0.50:
                    continue
                q = c[j] / float(m['close_raw'].iloc[j])
                w0, w1 = max(0, i - 28), min(len(c) - 1, j + 32)
                qq = c[w0:w1 + 1] / m['close_raw'].to_numpy()[w0:w1 + 1]
                if not np.allclose(qq, q, rtol=1e-6):
                    continue        # 窗口内有公司行动，真实价坐标不恒定
                sw = d66.swing_lows(adj['l'], d66.rolling_min_centered(adj['l'], 2),
                                    i + 1, min(i + 40, len(c) - d66.H - 2), 2, 3)
                if len(sw) < 3:
                    continue
                k0, L0, _ = sw[0]
                if abs(L0 - r['nrl']) > 1e-6 * max(1, abs(L0)):
                    continue        # 与 d66 记录不一致，不画
                picked.append(dict(row=r.to_dict(), grp=grp, oc=want, q=q,
                                   i=i, j=j, w0=w0, w1=w1, sw=sw[:3],
                                   m=m, adj=adj, dates=dates, name=name_map().get(str(r['sym']), '')))
                used_sym.add(r['sym'])
                got += 1
            if got < need:
                print('[d67] WARN 配额不足 %s/%s: %d/%d' % (grp, want, got, need))
    return picked


def load_one(key, fp):
    if fp is None:
        return None
    mkt, sym = key
    m = d50.load_raw(mkt, sym, fp)
    if m is None or len(m) < 200:
        return None
    adj, _ = d50.build_adj(m)
    dates = m['d'].to_numpy()
    return m, adj, dates, {str(x)[:10]: k for k, x in enumerate(dates)}


def draw_case(p, ax=None, axv=None, compact=False):
    r, adj, m = p['row'], p['adj'], p['m']
    c0, h0, l0, o0, v0 = (adj[k] for k in ('c', 'h', 'l', 'o', 'v'))
    q, i, j, w0, w1 = p['q'], p['i'], p['j'], p['w0'], p['w1']
    o, h, l, c, v = o0 / q, h0 / q, l0 / q, c0 / q, v0 * q
    P, NRL, E = r['pivot'] / q, r['nrl'] / q, r['entry'] / q
    k0, L0, _ = p['sw'][0]
    k1, L1, _ = p['sw'][1]
    k2, L2, _ = p['sw'][2]
    ks = [k0, k1, k2]
    ls = [L0 / q, L1 / q, L2 / q]
    x = np.arange(w0, w1 + 1)
    cols = [UP if c[k] >= o[k] else DN for k in x]

    if ax is None:
        fig, (ax, axv) = plt.subplots(2, 1, figsize=(10.6, 5.8), sharex=True,
                                      gridspec_kw={'height_ratios': [3.4, 1]})
        own = True
    else:
        own = False

    for k in x:
        ax.plot([k, k], [l[k], h[k]], color=UP if c[k] >= o[k] else DN, lw=.7, zorder=2)
        ax.add_patch(Rectangle((k - .34, min(o[k], c[k])), .68,
                               max(abs(c[k] - o[k]), (h[k] - l[k]) * .012),
                               facecolor=UP if c[k] >= o[k] else DN,
                               edgecolor=UP if c[k] >= o[k] else DN, zorder=3))

    # 进场后 20 日观察窗
    ax.axvspan(j, min(j + 20, w1), color='#f2c14e', alpha=.10, zorder=0)
    ax.axhline(P, color=ORANGE, ls='--', lw=1.3, zorder=4,
               label='前高 P %.2f' % P)
    ax.axhline(NRL, color=RED, ls='-', lw=1.7, zorder=4,
               label='NRL 止损 %.2f' % NRL)
    ax.axhline(E, color=GREY, ls=':', lw=1.1, zorder=4,
               label='进场 %.2f' % E)
    ax.axvline(i, color=PURPLE, ls='-.', lw=1.1, zorder=4, label='T0 突破')
    ax.plot(ks, ls, color=BLUE, lw=1.3, ls='--', marker='o', ms=5.5,
            zorder=6, label='higher lows')
    ax.annotate('NRL', (k0, ls[0]), xytext=(4, -16), textcoords='offset points',
                fontsize=8, color=RED, fontweight='bold')
    ax.annotate('HL1', (k1, ls[1]), xytext=(3, 7), textcoords='offset points',
                fontsize=8, color=BLUE)
    ax.annotate('HL2', (k2, ls[2]), xytext=(3, 7), textcoords='offset points',
                fontsize=8, color=BLUE)
    ax.plot(j, E, marker='^', ms=11, color='#1f6f4a', zorder=8)
    ax.annotate('Entry', (j, E), xytext=(5, 12), textcoords='offset points',
                fontsize=8.5, color='#1f6f4a', fontweight='bold')
    ax.text(j + 10, .965, '进场后 20 日', transform=ax.get_xaxis_transform(),
            fontsize=7.5, color='#a07c1f', ha='center', va='top')

    nm = p['name'] or ''
    head = ('%s %s' % (r['sym'], nm)).strip()
    ax.set_title('%s ｜ %s ｜ T0 %s → 进场 %s\n'
                 'NRL %s前高（%.2f%%）· 止损宽 %.1f%% · 等 %d 根 · '
                 '20日最高 %+.1f%% · 移动止盈 R %+.2f'
                 % (head, p['grp'], r['d0'], r['d1'],
                    '高于' if r['case'] == 1 else '低于',
                    100 * abs(r['nrl_gap']), 100 * r['width'], r['days_wait'],
                    100 * r['mfe20'], r['r_trail']),
                 fontsize=10 if not compact else 8.6, pad=6)
    ax.set_ylabel('真实价', fontsize=8)
    ax.legend(loc='upper left', fontsize=7.2 if not compact else 6.2, ncol=2,
              framealpha=.9)
    ax.grid(alpha=.16, lw=.5)
    ax.set_xlim(w0 - .8, w1 + .8)

    vmax = max(np.nanmax(v[x]), 1)
    vol20 = pd.Series(v).rolling(20).mean().to_numpy()
    axv.bar(x, v[x] / vmax, color=cols, width=.66)
    axv.plot(x, vol20[x] / vmax, color=PURPLE, lw=1.0)
    axv.set_ylabel('相对量', fontsize=8)
    axv.grid(alpha=.16, lw=.5)
    step = max(1, (w1 - w0) // 6)
    ticks = list(range(w0, w1 + 1, step))
    axv.set_xticks(ticks)
    axv.set_xticklabels([str(p['dates'][k])[5:] for k in ticks], fontsize=7.5)

    if own:
        fig.subplots_adjust(left=.085, right=.985, top=.87, bottom=.09, hspace=.08)
        return fig


def note_of(p):
    r = p['row']
    if r['case'] == 1:
        s = '红线（NRL）在橙线（前高）**上方**：回落没跌破前高，属于浅回踩。'
    elif r['above_pivot_at_entry']:
        s = ('红线（NRL）在橙线**下方**，回踩时确实跌破过前高（shakeout）；'
             '随后两个抬高底把价格重新推上前高才进场，橙线此刻已在买入价下方。')
    else:
        s = ('红线（NRL）在橙线**下方**，且进场价仍在橙线之下 —— '
             '**前高根本不能当止损**（止损位会落在买入价上方），只能挂 NRL。')
    tail = ('进场后 20 日最高 %+.1f%%，%s +10%%；移动止盈 R %+.2f。'
            % (100 * r['mfe20'], '达到' if r['mfe20'] >= .10 else '没到', r['r_trail']))
    return s + tail


def write_md(picks):
    A = []
    A.append('# NRL 形态 · 十个真实 K 线案例（只看图，不做新统计）')
    A.append('')
    A.append('> 2026-11-12 · 来源 `nrl_stop.parquet`（d66 全量 40,437 笔 MAIN 结构）· **纯只读**，'
             '默认口径 / 信号池 / 名单 / Word / `RESULT.md` 一个字未改。')
    A.append('')
    A.append('**看图方法**：橙虚线 = T0 突破的前高 P；**红实线 = NRL 止损**；'
             '蓝虚线三点 = 回落首低 NRL → HL1 → HL2（higher lows）；'
             '绿色三角 = 第 2 个 higher low 的确认日收盘进场；淡黄带 = 进场后 20 日。'
             'K 线为真实可成交价，红涨绿跌。')
    A.append('')
    A.append('**抽样说明**（不是挑漂亮图）：三组分层配额 3 / 4 / 3，每组再按赢 '
             '（20 日最高 ≥ +10%）与输（移动止盈 R < −0.5）配额；固定随机种子 '
             '`20261112`；只加了几条「几何可读」过滤（回落 −30%~−3.5%、'
             'HL2 高于 NRL 2%~24%、平台 8–30 根、等待 8–38 根、止损宽 4%~28%、'
             '2016 年后、窗口内无公司行动），并排除 603499 / 600759 及 T0 前 '
             '60 根涨幅 >90% 或前 20 根 >50% 的加速末端。每只股票最多 1 例。')
    A.append('')
    A.append('| # | 代码 名称 | T0 突破 | 进场日 | 情况 | NRL vs 前高 | 进场 vs 前高 | 止损宽 | 等待 | 20日最高 | R |')
    A.append('|---|---|---|---|---|---|---|---|---|---|---|')
    for n, p in enumerate(picks, 1):
        r = p['row']
        if r['above_pivot_at_entry']:
            pos = '上方 %+.1f%%' % (100 * r['pivot_gap'])
        elif abs(r['pivot_gap']) < 1e-4:
            pos = '≈ 等于前高（E=P）'
        else:
            pos = '下方 %+.2f%%' % (100 * r['pivot_gap'])
        A.append('| %02d | %s | %s | %s | %s | %+.1f%% | %s | %.1f%% | %d 根 | %+.1f%% | %+.2f |'
                 % (n, ('%s %s' % (r['sym'], p['name'])).strip(), r['d0'], r['d1'], p['grp'],
                    100 * r['nrl_gap'], pos,
                    100 * r['width'], r['days_wait'], 100 * r['mfe20'], r['r_trail']))
    A.append('')
    A.append('## 逐案看图')
    A.append('')
    for n, p in enumerate(picks, 1):
        A.append('### %02d · %s · %s · %s' %
                 (n, ('%s %s' % (p['row']['sym'], p['name'])).strip(), p['grp'],
                  '达标' if p['oc'] == 'win' else '未达标/亏损'))
        A.append('')
        A.append('![case %02d](figs/nrl_cases/case_%02d.png)' % (n, n))
        A.append('')
        A.append(note_of(p))
        A.append('')
    A.append('## 看图之后')
    A.append('')
    A.append('- **理解对的部分**：突破后确实普遍存在「回落首低 → 低点依次抬高 → 第二个抬高底」'
             '这段结构；NRL 低于前高的 shakeout（情况二）是真实存在的大类，'
             '现行 `d50` 的 `l[j] < P: break` 把它整类排除了。')
    A.append('- **图上直接看得见的代价**：止损红线离进场价通常有 10% 上下（现行窄止损 3–5%），'
             '从 T0 到进场要等 10–30 根 K 线，进场价常已高于前高；'
             '情况二·仍在前高下那几例，橙线在买入价上方，前高止损在物理上放不了。')
    A.append('- **不要从 10 张图读胜率**：赢/输是配额指定的，'
             '统计结论请看 `NRL_STOP.md`（NRL 全 46.8% / 情况一 50.8% / '
             '情况二·已站回 47.3% / 仍在前高下 41.7%，随机 41.4%）。')
    A.append('- **处置不变**：不进口径、不升硬过滤、不筛候选、不动 Word。')
    A.append('')
    A.append('总览图：`figs/nrl_cases_overview.png`；单页画廊：`NRL_CASES.html`。')
    with open(MD, 'w', encoding='utf-8') as f:
        f.write('\n'.join(A) + '\n')


def write_html(picks):
    cards = []
    for n, p in enumerate(picks, 1):
        fp = os.path.join(CASEDIR, 'case_%02d.png' % n)
        b64 = base64.b64encode(open(fp, 'rb').read()).decode('ascii')
        r = p['row']
        head = ('%s %s' % (r['sym'], html_mod.escape(p['name']))).strip()
        cards.append('''
<section class="card">
  <h2>%02d · %s <span class="tag">%s</span> <span class="tag %s">%s</span></h2>
  <div class="meta">T0 %s → 进场 %s ｜ NRL %s前高 %.1f%% ｜ 止损宽 %.1f%% ｜
      等待 %d 根 ｜ 20日最高 <b>%+.1f%%</b> ｜ R <b>%+.2f</b></div>
  <img src="data:image/png;base64,%s" alt="case %02d">
  <p class="note">%s</p>
</section>''' % (n, head, p['grp'],
                 'ok' if p['oc'] == 'win' else 'bad',
                 '达标' if p['oc'] == 'win' else '未达标/亏损',
                 r['d0'], r['d1'], '高于' if r['case'] == 1 else '低于',
                 100 * abs(r['nrl_gap']), 100 * r['width'], r['days_wait'],
                 100 * r['mfe20'], r['r_trail'], b64, n,
                 html_mod.escape(note_of(p)).replace('**', '')))
    doc = '''<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>NRL 形态 · 十个真实 K 线案例</title>
<style>
:root{--bg:#f7f8fa;--card:#fff;--txt:#1f2937;--sub:#6b7280;--line:#e5e7eb;--blue:#4b8bf5}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--txt);
font-family:"Microsoft YaHei","PingFang SC",system-ui,sans-serif;line-height:1.65}
.wrap{max-width:1080px;margin:0 auto;padding:28px 20px 60px}
h1{font-size:25px;margin:0 0 6px}.sub{color:var(--sub);font-size:13.5px;margin-bottom:18px}
.legend{background:#eef4ff;border:1px solid #d6e4ff;border-radius:10px;padding:12px 16px;
font-size:13.5px;margin-bottom:8px}
.card{background:var(--card);border:1px solid var(--line);border-radius:12px;
padding:16px 18px;margin:16px 0;box-shadow:0 1px 3px rgba(16,24,40,.04)}
.card h2{font-size:17px;margin:0 0 4px}
.tag{font-size:12px;font-weight:400;color:#475467;background:#f2f4f7;border-radius:5px;
padding:2px 8px;margin-left:6px;vertical-align:2px}
.tag.ok{background:#e8f6ee;color:#1f6f4a}.tag.bad{background:#fdecec;color:#a33}
.meta{color:var(--sub);font-size:12.5px;margin-bottom:8px}
.meta b{color:var(--txt)}
.card img{width:100%;display:block;border:1px solid #f0f1f3;border-radius:8px}
.note{font-size:13.5px;margin:10px 2px 0;color:#374151}
.foot{color:var(--sub);font-size:13px;border-top:1px solid var(--line);
margin-top:24px;padding-top:14px}
</style></head><body><div class="wrap">
<h1>NRL 形态 · 十个真实 K 线案例</h1>
<div class="sub">2026-11-12 · 只读核对 image5 概念草图，不做新统计、不改任何口径 ·
数据源 d66 全量 40,437 笔结构</div>
<div class="legend"><b>看图方法</b>：橙虚线 = T0 突破的前高 P；
<span style="color:#c0392b"><b>红实线 = NRL 止损</b></span>；
蓝虚线三点 = 回落首低 NRL → HL1 → HL2（higher lows）；
绿色三角 = 第二个 higher low 确认日收盘进场；淡黄带 = 进场后 20 日；红涨绿跌，真实价。</div>
<!--CARDS-->
<div class="foot">抽样：三组分层 3/4/3 + 赢输配额 + 固定随机种子 20261112 +
几何可读过滤；排除 603499 / 600759 与 T0 前加速末端。赢/输是配额指定，
<b>不要从 10 张图读胜率</b>；统计结论见 NRL_STOP.md。处置：不进口径、不升硬过滤、不筛候选、不动 Word。</div>
</div></body></html>'''.replace('<!--CARDS-->', '\n'.join(cards))
    with open(HTML, 'w', encoding='utf-8') as f:
        f.write(doc)


def main():
    os.makedirs(CASEDIR, exist_ok=True)
    picks = pick_cases()
    print('[d67] picked', len(picks), 'cases')
    for n, p in enumerate(picks, 1):
        print('  %02d %s %s %s %s %s' % (n, p['row']['sym'], p['row']['d0'],
                                         p['grp'], p['oc'], p['name']))
        fig = draw_case(p)
        fig.savefig(os.path.join(CASEDIR, 'case_%02d.png' % n), dpi=140, facecolor='white')
        plt.close(fig)

    fig = plt.figure(figsize=(19, 25))
    gs = fig.add_gridspec(5, 2, left=.045, right=.99, top=.968, bottom=.02,
                          hspace=.34, wspace=.10)
    for n, p in enumerate(picks, 1):
        cell = gs[(n - 1) // 2, (n - 1) % 2].subgridspec(
            2, 1, height_ratios=[3.4, 1], hspace=.06)
        ax = fig.add_subplot(cell[0])
        axv = fig.add_subplot(cell[1], sharex=ax)
        draw_case(p, ax=ax, axv=axv, compact=True)
    fig.suptitle('NRL 形态 · 十个真实 K 线案例（只读核对，非推荐；赢/输为配额指定）',
                 fontsize=17, y=.995)
    fig.savefig(OVERVIEW, dpi=105, facecolor='white')
    plt.close(fig)

    write_md(picks)
    write_html(picks)
    print('[d67] wrote', MD, HTML, OVERVIEW, CASEDIR)


if __name__ == '__main__':
    main()
