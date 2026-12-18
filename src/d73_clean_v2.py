# -*- coding: utf-8 -*-
r"""d73 —— 形态修正 v2：新增研究池判据并「重新研究」。

触发：用户 22:46 指出随机案例 #07 603066 是「突破后 A 杀 + 进场深跌前高下 +
两个低点几乎重合」的假形态；22:50 授权「修改！重新研究！」。

v2 = d69 pass_clean 且同时满足（全部只用 T0..进场日的可观测数据，无未来函数）：
  B1  pull_depth > -0.22          回撤不许是 A 杀（沿用 d69 pick_cases 展示层已用阈值）
  C1  (HL2-HL1)/E >= 0.5%        相邻两个 higher low 必须真抬高
  A1  E/P - 1 >= -5%             进场最多比前高低 5%，允许浅 shakeout，
                                 保留用户点名锚点 600159（-4.5%）；严格 E>P 会砍掉它

默认信号池（2,181 strict / Word / 每日流程 / RESULT.md / 11-9 名单）一个字不动；
v2 是**只读研究池**，历史文件（d69/d71/d72 及其报告）追加式保留、不覆盖。

产物：CLEAN_V2.md / .json / clean_v2.parquet / figs\clean_v2.png
      CLEAN_V2_CASES.html / clean_v2_cases.json
      figs\clean_v2_cases\case_01..10.png / figs\clean_v2_cases_overview.png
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
import d68_nrl_contraction as d68
import d71_hl2_stop as d71
import d72_random_cases as d72

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei']
plt.rcParams['axes.unicode_minus'] = False

FIX = d50.OUT
IN_PQ = d71.OUT_PQ                   # 00_fix/hl2_stop.parquet, 1,311 笔 pass_clean + 实际出场路径
OUT_PQ = os.path.join(FIX, 'clean_v2.parquet')
OUT_JSON = os.path.join(FIX, 'clean_v2.json')
OUT_MD = os.path.join(FIX, 'CLEAN_V2.md')
OUT_PNG = os.path.join(FIX, 'figs', 'clean_v2.png')
CASEDIR = os.path.join(FIX, 'figs', 'clean_v2_cases')
OVERVIEW = os.path.join(FIX, 'figs', 'clean_v2_cases_overview.png')
CASES_HTML = os.path.join(FIX, 'CLEAN_V2_CASES.html')
CASES_JSON = os.path.join(FIX, 'clean_v2_cases.json')

PULL_MIN = -0.22
STEP_MIN = 0.005
PIV_GAP_MIN = -0.05
SEED = 202611132253
N_CASES = 10
# 603066 按用户 22:46 指示加入「案例排除表」（与 603499/600759 同款）；
# 注意 v2 判据本身已把该笔剔除，这里是案例层的双保险。
EXCLUDE_CASES = {'603499', '600759', '603066'}
ANCHORS = ('NRL', 'HL1', 'HL2')
CURRENT = '2,181 笔 strict / 20日≥10% 42.32% / R 0.1202 / 11-9 名单 85 候选·12 列示·0 确认'

V1, V2 = '#8b98ab', '#d64545'


def build(d):
    hl_step = (d['hl2'] - d['hl1']) / d['entry']
    piv_gap = d['entry'] / d['pivot'] - 1
    b1 = d['pull_depth'] > PULL_MIN
    c1 = hl_step >= STEP_MIN
    a1 = piv_gap >= PIV_GAP_MIN
    d = d.copy()
    d['hl_step'] = hl_step
    d['pivot_gap'] = piv_gap
    d['pass_b1'] = b1
    d['pass_c1'] = c1
    d['pass_a1'] = a1
    d['pass_v2'] = b1 & c1 & a1
    return d


def line_metrics(x):
    return dict(n=int(len(x)),
                path_hit=round(float(100 * (x.mfe20 >= .10).mean()), 2),
                nrl_realized=round(float(100 * (x.mfe_NRL_85 >= .10).mean()), 2),
                hl2_realized=round(float(100 * (x.mfe_HL2_85 >= .10).mean()), 2))


def analyse(d):
    v2 = d[d.pass_v2]
    v1 = d
    funnel = [
        ('v1：d69 pass_clean（改前主口径）', v1, True),
        ('+ B1 回撤 > −22%（排除 A 杀）', d[d.pass_b1], True),
        ('+ C1 HL2−HL1 ≥ 0.5%（低点真抬高）', d[d.pass_b1 & d.pass_c1], True),
        ('+ A1 E ≥ 0.95P（不许深跌前高下）= v2', v2, True),
        ('对照：若 A2 严格 E>P（会砍掉 600159）', d[d.pass_b1 & d.pass_c1 & (d.pivot_gap >= 0)], False),
    ]
    fun = [dict(step=nm, **line_metrics(x), main=main) for nm, x, main in funnel]

    removed = d[~d.pass_v2]
    rm = line_metrics(removed)
    rm['nrl_hit_n'] = int((removed.mfe_NRL_85 >= .10).sum())
    rm['pnl_NRL'] = round(float(100 * removed.pnl_NRL_85.mean()), 3)
    rm['pull_med'] = round(float(100 * removed.pull_depth.median()), 2)
    rm['still_below_pivot'] = round(float(100 * (removed.pivot_gap < 0).mean()), 2)

    # 锚点校验：用户点名的两个形态必须仍在 v2
    anchors = []
    for s in ('688158', '600159'):
        for _, q in d[d.sym.astype(str) == s].iterrows():
            anchors.append(dict(sym=s, d0=str(q['d0']), d1=str(q['d1']),
                                pull=round(float(q['pull_depth']), 4),
                                step=round(float(q['hl_step']), 4),
                                piv_gap=round(float(q['pivot_gap']), 4),
                                v2=bool(q['pass_v2']),
                                strict_e_gt_p=bool(q['pivot_gap'] >= 0),
                                mfe20=round(float(100 * q['mfe20']), 2)))

    # 判据边际（单独 + 组合）
    marginal = {}
    for nm, m in [('B1 回撤>−22%', d.pass_b1), ('C1 抬高≥0.5%', d.pass_c1),
                  ('A1 E≥0.95P', d.pass_a1), ('A2 严格 E>P', d.pivot_gap >= 0),
                  ('B1+C1', d.pass_b1 & d.pass_c1), ('v2 = B1+C1+A1', d.pass_v2)]:
        marginal[nm] = line_metrics(d[m])

    # 603066 逐笔状态
    bad = []
    for _, q in d[d.sym.astype(str) == '603066'].iterrows():
        bad.append(dict(d0=str(q['d0']), d1=str(q['d1']),
                        pull=round(float(q['pull_depth']), 4),
                        step=round(float(q['hl_step']), 4),
                        piv_gap=round(float(q['pivot_gap']), 4),
                        v2=bool(q['pass_v2'])))

    return dict(
        meta=dict(trigger='用户 22:46 指出 603066 不符合 / 22:50 授权「修改！重新研究！」',
                  v2_rule=dict(pull_depth_gt=PULL_MIN, hl_step_gte=STEP_MIN,
                               pivot_gap_gte=PIV_GAP_MIN),
                  source=os.path.basename(IN_PQ), current_untouched=CURRENT,
                  seed=SEED),
        funnel=fun, marginal=marginal, removed=rm, anchors=anchors, cases_603066=bad,
        v1=d71.analyse(v1, dict(tag='v1 pass_clean')),
        v2=d71.analyse(v2, dict(tag='v2 clean')))


# ---------------- 图 ----------------

def make_fig(res):
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    f = res['funnel']
    labels = [x['step'].replace('（', '\n（').replace('= v2', '= v2') for x in f[:4]]
    vals = [x['n'] for x in f[:4]]
    ax = axes[0][0]
    bars = ax.barh(range(4), vals, color=['#8b98ab', '#6f9fd8', '#4b8bf5', '#d64545'])
    ax.set_yticks(range(4))
    ax.set_yticklabels(labels, fontsize=7.5)
    ax.invert_yaxis()
    for i, b in enumerate(bars):
        ax.text(b.get_width() + 12, b.get_y() + b.get_height() / 2,
                '%d 笔' % vals[i], va='center', fontsize=9)
    ax.set_xlim(0, max(vals) * 1.22)
    ax.set_title('① 形态修正漏斗（1,311 → v2）', fontsize=11)
    ax.grid(alpha=.2, axis='x')

    for k, (key, title) in enumerate([('realized', '② 真吃到 ≥10%（含止损的实际持有路径）'),
                                      ('pnl', '③ 同仓位净收益均值 %')]):
        ax = axes[0][1] if k == 0 else axes[1][0]
        a = [res['v1']['base'][nm][key] for nm in ANCHORS]
        b = [res['v2']['base'][nm][key] for nm in ANCHORS]
        x = np.arange(3)
        ax.bar(x - .18, a, .36, color=V1, label='v1 1,311 笔')
        ax.bar(x + .18, b, .36, color=V2, label='v2 712 笔')
        for i, (u, v) in enumerate(zip(a, b)):
            fmt = '%.3f' if key == 'pnl' else '%.1f'
            ax.text(i - .18, u, fmt % u, ha='center', va='bottom', fontsize=7.5)
            ax.text(i + .18, v, fmt % v, ha='center', va='bottom', fontsize=7.5)
        ax.set_xticks(x)
        ax.set_xticklabels(['NRL', 'HL1', 'HL2'])
        ax.set_title(title, fontsize=11)
        ax.legend(fontsize=8)
        ax.grid(alpha=.2, axis='y')

    ax = axes[1][1]
    c1, c2 = res['v1']['cut'], res['v2']['cut']
    groups = ['被 HL2 砍掉的\n主升浪笔数', '占 NRL 真吃到\n比例 %', '净收益差\nNRL→HL2 (pp)']
    g1 = [c1['n'], c1['share_of_nrl_hits'],
          round(c1['pnl_NRL'] - c1['pnl_HL2'], 2)]
    g2 = [c2['n'], c2['share_of_nrl_hits'],
          round(c2['pnl_NRL'] - c2['pnl_HL2'], 2)]
    x = np.arange(3)
    ax.bar(x - .18, g1, .36, color=V1, label='v1')
    ax.bar(x + .18, g2, .36, color=V2, label='v2')
    for i, (u, v) in enumerate(zip(g1, g2)):
        ax.text(i - .18, u, str(u), ha='center', va='bottom', fontsize=8)
        ax.text(i + .18, v, str(v), ha='center', va='bottom', fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(groups, fontsize=8)
    ax.set_title('④ 形态干净后，HL2 仍砍主升浪吗？', fontsize=11)
    ax.legend(fontsize=8)
    ax.grid(alpha=.2, axis='y')
    fig.suptitle('d73 形态修正 v2：默认口径未动，只重定义只读研究池', fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, .95])
    fig.savefig(OUT_PNG, dpi=125)
    plt.close(fig)


# ---------------- 10 个新随机案例 ----------------

def make_cases(d):
    pool = d[d.pass_v2 & ~d.sym.astype(str).isin(EXCLUDE_CASES)].reset_index(drop=True)
    rng = np.random.default_rng(SEED)
    order = rng.permutation(len(pool))
    files = {(m, s): fp for m, s, fp in d50.file_list()}
    os.makedirs(CASEDIR, exist_ok=True)
    cards, pngs, skipped = [], [], 0
    for idx in order:
        if len(cards) >= N_CASES:
            break
        r = pool.iloc[int(idx)]
        info = d68.load_one((r.mkt, str(r.sym)), files.get((r.mkt, str(r.sym))))
        if info is None:
            skipped += 1
            continue
        _, adj, dates = info
        pos = {str(x)[:10]: k for k, x in enumerate(dates)}
        i, j = pos.get(r.d0), int(r.d1_idx)
        if i is None or j + 20 >= len(adj['c']):
            skipped += 1
            continue
        n = len(cards) + 1
        fig = d72.draw_case(r, adj, dates, i, j, n)
        ax = fig.axes[0]
        ax.text(.99, .02,
                'v2 判据：回撤 %+.1f%% (>−22%%) · 低点抬高 %.2f%% (≥0.5%%) · 进场/前高 %+.1f%% (≥−5%%)'
                % (100 * r['pull_depth'], 100 * r['hl_step'], 100 * r['pivot_gap']),
                transform=ax.transAxes, ha='right', va='bottom', fontsize=7.5,
                color='#333', bbox=dict(boxstyle='round,pad=.3', fc='#fff', ec='#d64545', alpha=.9))
        out = os.path.join(CASEDIR, 'case_%02d.png' % n)
        fig.savefig(out, dpi=115)
        plt.close(fig)
        with open(out, 'rb') as f:
            b64 = base64.b64encode(f.read()).decode('ascii')
        cards.append(dict(n=n, sym=str(r.sym), d0=str(r.d0), d1=str(r.d1),
                          tag=d72.case_tag(r), b64=b64, tbl=d72.metrics_table(r),
                          pull=round(float(100 * r['pull_depth']), 1),
                          step=round(float(100 * r['hl_step']), 2),
                          piv=round(float(100 * r['pivot_gap']), 1),
                          src_idx=int(idx), row=r))
        pngs.append(out)

    head = [
        '<!doctype html><meta charset="utf-8"><title>v2 形态修正 · 随机 10 例</title>',
        '<style>body{font-family:"Microsoft YaHei",sans-serif;background:#fafbfc;color:#222;'
        'margin:24px;max-width:1180px}h1{font-size:20px}p{font-size:13px;line-height:1.7;color:#444}'
        '.card{background:#fff;border:1px solid #e3e6ea;border-radius:8px;padding:12px;margin:14px 0}'
        'img{width:100%}.t{font-size:13px;color:#555;margin-bottom:6px}'
        '.v{font-size:12px;color:#a33;margin:6px 0}'
        'table.m{border-collapse:collapse;width:100%;font-size:12px;margin-top:8px}'
        'table.m th,table.m td{border:1px solid #e6e9ed;padding:4px 8px;text-align:center}'
        'table.m th{background:#f4f6f9;color:#555}</style>',
        '<h1>v2 形态修正后 · 纯随机 %d 例</h1>' % len(cards),
        '<p><b>改了什么：</b>在 <code>pass_clean</code> 上新增三条只用进场前可观测数据的判据：'
        '① 回撤 <code>pull_depth &gt; −22%%</code>（沿用 d69 展示层阈值，排除 A 杀）；'
        '② <code>(HL2−HL1)/E ≥ 0.5%%</code>（两个低点必须真抬高）；'
        '③ <code>E/P−1 ≥ −5%%</code>（进场不许深跌在前高下，保留浅 shakeout）。'
        '1,311 → <b>%d</b> 笔。默认信号池 / Word / 每日流程 / <code>RESULT.md</code> 未动。</p>' % int(d.pass_v2.sum()),
        '<p><b>抽样：</b>v2 池剔除案例排除表 %s 后等概率无放回抽 %d 笔，种子 <code>%d</code>，'
        '不按涨跌/是否被扫/形态干净度筛选，顺延 %d 笔。换一批：<code>--seed</code>。</p>'
        % (' / '.join(sorted(EXCLUDE_CASES)), len(cards), SEED, skipped),
        '<p><b>读图：</b>灰虚线前高 P、红实线 NRL、橙点划线 HL1、蓝虚线 <b>HL2 窄止损</b>、'
        '绿三角进场；每图右下红框标出该例三条 v2 判据实测值。'
        '「60日触线」是路径标记，不等于真实以止损价离场。'
        '⚠️ 随机样本只用于核对形态，<b>不可读胜率</b>。</p>',
    ]
    for c in cards:
        head.append('<div class="card"><div class="t">#%02d  %s · %s → %s ｜ %s</div>'
                    '<img src="data:image/png;base64,%s">'
                    '<div class="v">v2：回撤 %+.1f%% · 低点抬高 %.2f%% · 进场/前高 %+.1f%%</div>'
                    '%s</div>'
                    % (c['n'], c['sym'], c['d0'], c['d1'], c['tag'], c['b64'],
                       c['pull'], c['step'], c['piv'], c['tbl']))
    with open(CASES_HTML, 'w', encoding='utf-8') as f:
        f.write('\n'.join(head))

    # 复用 d72 总览函数，仅运行时改输出路径（不改 d72 源文件）
    d72.OVERVIEW = OVERVIEW
    d72.make_overview(pngs, cards)

    manifest = dict(seed=SEED, n=len(cards), pool_v2=int(d.pass_v2.sum()),
                    exclude=sorted(EXCLUDE_CASES), skipped=skipped,
                    picks=[dict(n=c['n'], src_idx=c['src_idx'], sym=c['sym'],
                                d0=c['d0'], d1=c['d1'], tag=c['tag'],
                                pull=c['pull'], step=c['step'], piv=c['piv'],
                                realized_HL2=round(float(100 * c['row']['mfe_HL2_85']), 2),
                                mfe20=round(float(100 * c['row']['mfe20']), 2)) for c in cards])
    with open(CASES_JSON, 'w', encoding='utf-8') as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2, default=float)
    return cards


# ---------------- 报告 ----------------

def tbl(rows, header):
    s = ['| ' + ' | '.join(header) + ' |', '|' + '---|' * len(header)]
    for r in rows:
        s.append('| ' + ' | '.join(str(x) for x in r) + ' |')
    return '\n'.join(s)


def make_md(res, cards):
    v1, v2 = res['v1'], res['v2']
    c1, c2 = v1['cut'], v2['cut']
    n2 = int(v2['base']['NRL']['n'])
    fun = res['funnel']

    s = [
        '# d73 · 形态修正 v2 与重新研究',
        '',
        '> 触发：用户 22:46 指出随机案例 #07 **603066 不符合**（突破后冲高 +23% → A 杀回 −7%，'
        '进场仍在前高下，两个 low 几乎重合）；22:50 授权「修改！重新研究！」。',
        '',
        '## 0. 代价表（治理 §2）',
        '',
        '| 项目 | 改前 | 改后 |',
        '|---|---|---|',
        '| 默认严格信号笔数 | 2,181 | **2,181（不变）** |',
        '| 默认 20日≥10% | 42.32% | **42.32%（不变）** |',
        '| 默认移动止盈 R | 0.1202 | **0.1202（不变）** |',
        '| 11/9 名单 | 85 候选 / 12 列示 / 0 确认 | **不变** |',
        '| 只读研究池 v1 → v2 | 1,311 笔 | **%d 笔（砍 %d 笔，%.1f%%）** |'
        % (n2, 1311 - n2, 100 * (1311 - n2) / 1311),
        '| v1 → v2 路径 20日≥10%% | %.2f%% | **%.2f%%** |'
        % (fun[0]['path_hit'], fun[3]['path_hit']),
        '| v1 → v2 NRL 真吃到≥10%% | %.2f%% | **%.2f%%** |'
        % (fun[0]['nrl_realized'], fun[3]['nrl_realized']),
        '| v1 → v2 HL2 真吃到≥10%% | %.2f%% | **%.2f%%** |'
        % (fun[0]['hl2_realized'], fun[3]['hl2_realized']),
        '',
        '**默认口径 `RESULT.md` / 2,181 笔名单 / Word / 每日流程 / 题库一律未动**；'
        'v2 只重定义只读研究池。历史文件（d69 / d71 / d72 及各自报告）追加式保留、不覆盖。',
        '',
        '## 1. 修改了什么（v2 判据）',
        '',
        '`v2 = pass_clean & B1 & C1 & A1`，三条全部只用 T0..进场日的可观测价格，无未来函数：',
        '',
        '| 判据 | 阈值 | 理由 |',
        '|---|---|---|',
        '| B1 回撤 | `pull_depth > −22%` | 沿用 d69 `pick_cases` 展示层**已有**阈值，'
        '排除「突破后 A 杀」；603066 为 −27.7% |',
        '| C1 低点抬高 | `(HL2−HL1)/E ≥ 0.5%` | d69 只约束 `hl2_vs_nrl ≤8%` 上限，'
        '没约束相邻 low 的下限；603066 仅 0.26% |',
        '| A1 进场位置 | `E/P−1 ≥ −5%` | 进场不许深跌在前高下；**保留浅 shakeout** |',
        '',
        '**为什么不是严格 `E>P`（A2）**：A2 会砍到 533 笔、涨幅数字更好看'
        '（43.15% / 44.09%），但会把用户点名锚点 **600159**（进场仍在前高下 4.5%）直接删掉，'
        '与 image5「情况二 shakeout 也是形态」冲突。A1 用 −5% 缓冲，两个锚点全留。',
        '',
        '## 2. 漏斗与判据边际',
        '',
        tbl([[x['step'], x['n'], '%.2f%%' % x['path_hit'],
              '%.2f%%' % x['nrl_realized'], '%.2f%%' % x['hl2_realized']] for x in fun],
            ['步骤', '笔数', '路径≥10%', 'NRL真吃到', 'HL2真吃到']),
        '',
        '单条边际：' + '；'.join('%s → %d 笔' % (k, v['n']) for k, v in res['marginal'].items()) + '。',
        '',
        '**锚点校验**：' + '；'.join(
            '%s %s→%s v2=%s（回撤 %.1f%% / 抬高 %.2f%% / 前高 %+.1f%%）'
            % (a['sym'], a['d0'], a['d1'], a['v2'], 100 * a['pull'],
               100 * a['step'], 100 * a['piv_gap']) for a in res['anchors']) + '。',
        '',
        '**603066 逐笔**：' + ('；'.join(
            '%s→%s 回撤 %.1f%% / 抬高 %.2f%% / 前高 %+.1f%% → v2=%s'
            % (b['d0'], b['d1'], 100 * b['pull'], 100 * b['step'],
               100 * b['piv_gap'], b['v2']) for b in res['cases_603066']) or '池内无') + '。',
        '',
        '## 3. 重新研究：三档止损 A/B（同一进场点只换 stop）',
        '',
    ]
    rows = []
    for nm in ANCHORS:
        a, b = v1['base'][nm], v2['base'][nm]
        rows.append([nm, '%d / %d' % (a['n'], b['n']),
                     '%.2f → %.2f' % (a['width'], b['width']),
                     '%.2f → %.2f' % (a['stopped'], b['stopped']),
                     '%.4f → %.4f' % (a['r_trail'], b['r_trail']),
                     '%+.3f → %+.3f' % (a['pnl'], b['pnl']),
                     '%.2f → %.2f' % (a['realized'], b['realized']),
                     '%.3f → %.3f' % (a['loss_med'] if a['loss_med'] is not None else 0,
                                      b['loss_med'] if b['loss_med'] is not None else 0)])
    s += [tbl(rows, ['止损锚', '笔数 v1/v2', '宽度%', '60日触线%', 'R', '净收益%',
                     '真吃到≥10%', '被扫亏损中位%']),
          '',
          '（`60日触线%` 沿用 d71 口径 `stop_*_85 == 1`，是路径标记；真实以止损价出场另见卡片表格。）',
          '',
          '## 4. 核心问题：形态干净后，HL2 窄止损还砍主升浪吗？',
          '',
          tbl([
              ['被 HL2 砍掉的主升浪', '%d 笔' % c1['n'], '%d 笔' % c2['n']],
              ['占 NRL 真吃到单', '%.2f%%' % c1['share_of_nrl_hits'], '%.2f%%' % c2['share_of_nrl_hits']],
              ['这批单 20 日路径最高中位', '%+.2f%%' % c1['mfe20_med'], '%+.2f%%' % c2['mfe20_med']],
              ['其中路径 ≥10%', '%.2f%%' % c1['path_hit10'], '%.2f%%' % c2['path_hit10']],
              ['净收益 NRL', '%+.3f%%' % c1['pnl_NRL'], '%+.3f%%' % c2['pnl_NRL']],
              ['净收益 HL2', '%+.3f%%' % c1['pnl_HL2'], '%+.3f%%' % c2['pnl_HL2']],
              ['NRL 真吃到≥10%', '%.2f%%' % c1['nrl_realized'], '%.2f%%' % c2['nrl_realized']],
              ['HL2 真吃到≥10%', '%.2f%%' % c1['hl2_realized'], '%.2f%%' % c2['hl2_realized']],
          ], ['指标', 'v1（1,311）', 'v2（%d）' % n2]),
          '',
          f'**没有解决，反而更集中。** 被 HL2 砍掉的单子从 {c1["n"]} 笔降到 {c2["n"]} 笔只是因为'
          f'样本少了；占 NRL 真吃到单的比例 **{c1["share_of_nrl_hits"]:.2f}% → {c2["share_of_nrl_hits"]:.2f}%** '
          f'不降反升，且这批单路径 ≥10% 从 **{c1["path_hit10"]:.2f}% → {c2["path_hit10"]:.2f}%** —— '
          f'形态越干净，HL2 扫掉的越纯粹是后面真有行情的单子。'
          f'HL2 档净收益 **{v1["base"]["HL2"]["pnl"]:+.3f}% → {v2["base"]["HL2"]["pnl"]:+.3f}%**、'
          f'R **{v1["base"]["HL2"]["r_trail"]:.4f} → {v2["base"]["HL2"]["r_trail"]:.4f}** 都更差。',
          '',
          f'三档 `去 top1%` 净收益全负（NRL {v2["base"]["NRL"]["pnl_trim"]:+.3f}% / '
          f'HL1 {v2["base"]["HL1"]["pnl_trim"]:+.3f}% / HL2 {v2["base"]["HL2"]["pnl_trim"]:+.3f}%），'
          f'HL1 档均值 {v2["base"]["HL1"]["pnl"]:+.3f}% 看似最好仍是右尾驱动，'
          f'**不能据此说 HL1 优于 NRL**。',
          '',
          '## 5. 被 v2 删掉的 %d 笔代价' % res['removed']['n'],
          '',
          '路径≥10%% **%.2f%%**、NRL 真吃到≥10%% **%d 笔（%.1f%%）**、'
          '净收益 NRL 均值 **%+.3f%%**、回撤中位 **%.1f%%**、'
          '其中 **%.1f%%** 进场仍在前高下。'
          % (res['removed']['path_hit'], res['removed']['nrl_hit_n'],
             100 * res['removed']['nrl_hit_n'] / max(1, res['removed']['n']),
             res['removed']['pnl_NRL'], res['removed']['pull_med'],
             res['removed']['still_below_pivot']),
          '',
          '## 6. 结论与处置',
          '',
          f'1. **形态确实变干净**：603066 两笔 A 杀／假抬高全部出局，两个点名锚点全留；'
          f'路径 20日≥10% **{fun[0]["path_hit"]:.2f}% → {fun[3]["path_hit"]:.2f}%**，'
          f'与现行 42.32% 基本持平、仅比随机 41.40% 高 '
          f'{fun[3]["path_hit"] - 41.40:.2f}pp —— **涨幅增量依然接近零**。'
          f'漏斗里真正的改善来自 C1 低点真抬高（{fun[2]["nrl_realized"]:.2f}%）与 '
          f'A1 站回前高（{fun[3]["nrl_realized"]:.2f}%），B1 单独排除 A 杀反而让 NRL 真吃到'
          f'从 {fun[0]["nrl_realized"]:.2f}% 微降到 {fun[1]["nrl_realized"]:.2f}%。'
          f'⚠️ `真吃到≥10%`（含止损）与现行 42.32%（不含止损的路径口径、不同样本）'
          f'**不是同一口径，不可直接相减**。',
          f'2. **HL2 窄止损的瓶颈没被形态修正解决**：v2 上 HL2 真吃到只从 '
          f'{v1["base"]["HL2"]["realized"]:.2f}% 到 {v2["base"]["HL2"]["realized"]:.2f}%，'
          f'净收益与 R 都更负，被砍主升浪占比不降反升（§4）。'
          f'瓶颈仍在止损锚本身，不在形态，也不在止盈规则（d71 已排除）。',
          f'3. **代价明确**：砍掉 {res["removed"]["n"]} 笔'
          f'（{100 * res["removed"]["n"] / 1311:.1f}%），其中 {res["removed"]["nrl_hit_n"]} 笔'
          f'是 NRL 能真吃到 ≥10% 的主升浪；这批单的路径≥10% 仅 '
          f'{res["removed"]["path_hit"]:.2f}%，比 v2 池低 '
          f'{fun[3]["path_hit"] - res["removed"]["path_hit"]:.2f}pp。',
          '4. **零默认口径改动**。v2 是只读研究池；若要把它升成默认信号池／Word 候选口径，'
          '属 §1 第 1、2 条，代价表已在 §0，需要再等用户一句话 + 改前快照 + §3 全验收。',
          '',
          '## 7. 新随机案例',
          '',
          '从 v2 池零筛选重抽 %d 例（种子 `%d`，排除表 %s），'
          '每图右下红框标三条 v2 判据实测值。见 `CLEAN_V2_CASES.html` 与 2×5 总览。'
          % (len(cards), SEED, ' / '.join(sorted(EXCLUDE_CASES))),
          '',
          tbl([[c['n'], c['sym'], c['d0'], c['d1'], '%+.1f' % c['pull'],
                '%.2f' % c['step'], '%+.1f' % c['piv'],
                '%+.1f' % (100 * c['row']['mfe20'])] for c in cards],
              ['#', '代码', 'T0', '进场', '回撤%', '抬高%', '前高%', '20日路径%']),
          '',
          '随机样本只用于核对形态，**不可读胜率**。',
          '',
      ]
    with open(OUT_MD, 'w', encoding='utf-8') as f:
        f.write('\n'.join(s))


def main():
    global SEED
    ap = argparse.ArgumentParser()
    ap.add_argument('--seed', type=int, default=SEED)
    ap.add_argument('--no-cases', action='store_true')
    args = ap.parse_args()
    SEED = args.seed

    d = build(pd.read_parquet(IN_PQ))
    d.to_parquet(OUT_PQ, index=False)
    res = analyse(d)
    with open(OUT_JSON, 'w', encoding='utf-8') as f:
        json.dump(res, f, ensure_ascii=False, indent=2, default=float)
    make_fig(res)
    cards = [] if args.no_cases else make_cases(d)
    make_md(res, cards)
    print('[d73] v1=%d → v2=%d (砍 %d, %.1f%%)' %
          (len(d), int(d.pass_v2.sum()), len(d) - int(d.pass_v2.sum()),
           100 * (1 - d.pass_v2.mean())))
    for nm in ANCHORS:
        a, b = res['v1']['base'][nm], res['v2']['base'][nm]
        print('[d73] %-3s 真吃到 %.2f%%→%.2f%%  净收益 %+.3f%%→%+.3f%%  R %.4f→%.4f'
              % (nm, a['realized'], b['realized'], a['pnl'], b['pnl'],
                 a['r_trail'], b['r_trail']))
    print('[d73] 被HL2砍主升浪 %d→%d 笔 (%.2f%%→%.2f%%)' %
          (res['v1']['cut']['n'], res['v2']['cut']['n'],
           res['v1']['cut']['share_of_nrl_hits'], res['v2']['cut']['share_of_nrl_hits']))
    print('[d73] wrote', OUT_MD, OUT_JSON, OUT_PQ, OUT_PNG, CASES_HTML, OVERVIEW)


if __name__ == '__main__':
    main()
