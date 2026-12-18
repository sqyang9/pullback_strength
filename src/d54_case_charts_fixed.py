# -*- coding: utf-8 -*-
"""
d54 — 修复口径新案例图（2026-11-09）

只做一件事：从「新的盘感模拟器」题库里挑 8 道典型题，把完整过程画出来，
让用户直观看到「突破前高 → 缩量收缩回踩 → 3–5% 窄止损介入 → 后面有没有涨幅」。

案例与题库 100% 同源（读 d53 生成的 bank_pre_web.js / bank_post_web.js），
所以每张图都能在训练器里对应到同一道题；价格是真实成交价坐标。

分组：大赢 ×2 / 小赢 ×2 / 干净止损 ×2 / 最高点落在出场后 ×2。

前置结构（用户 2026-11-09 反馈）：603499 / 600759 属于「大涨后 A 杀崩盘」，
T1 的缩量/压缩数值虽然全过，但 T0 之前是加速末端而非压缩平台。
本版按 T0 前 60 日涨幅、60 日箱体、20 日内涨停次数标注前置结构，
案例一律排除「加速末端」，优先选「压缩平台」。标签同步显示在盘感训练器右侧。

输出：00_fix/figs/case_v2_01..08.png、cases_v2_overview.png、00_fix/CASES_V2.md
"""
import json
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Rectangle

sys.stdout.reconfigure(encoding='utf-8', errors='replace')
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei']
plt.rcParams['axes.unicode_minus'] = False

FIX = r'E:\00_programing\A股数据\research\pullback_strength\00_fix'
WEBDATA = r'C:\Users\003905\WorkBuddy\Claw\pullback-trainer-web\data'
FIGS = os.path.join(FIX, 'figs')
os.makedirs(FIGS, exist_ok=True)

UP, DOWN = '#d64545', '#2e9e5b'   # 红涨绿跌
BLUE, ORANGE, PURPLE = '#4b8bf5', '#e08a1e', '#8a63d2'


def load_bank(path, key):
    s = open(path, 'r', encoding='utf-8').read()
    i = s.index('window.__BANK')
    return json.loads(s[s.index('=', i) + 1:].strip().rstrip(';'))


def decode(s):
    """与 utils/kline_web.js::decode 完全一致：价格 ×10000、量 /1000 取整。"""
    out = []
    for row in s.split(';'):
        if not row:
            continue
        p = row.split(',')
        out.append(dict(d=p[0], o=int(p[1]) / 10000.0, h=int(p[2]) / 10000.0,
                        l=int(p[3]) / 10000.0, c=int(p[4]) / 10000.0,
                        v=int(p[5]) * 1000.0))
    return out


def pc(x):
    if x is None:
        return '—'
    return ('+' if x >= 0 else '') + '%.1f%%' % (x * 100)


def rr(x):
    if x is None:
        return '—'
    return ('+' if x >= 0 else '') + '%.2fR' % x


def pre_shape(c):
    """T0 之前的结构：优先读 d55 落盘到题库的 preStruct；旧题库无该字段时才现算兜底。"""
    ps = c.get('preStruct') or {}
    if ps.get('tag'):
        return dict(run=float(ps.get('run') or 0.0), box=float(ps.get('box') or 0.0),
                    nlim=int(ps.get('nlim') or 0), tag=str(ps['tag']))
    b = decode(c['pre'])
    ds = [x['d'] for x in b]
    key = c['d0'].replace('-', '')
    i0 = ds.index(key) if key in ds else max(0, len(b) - 20)
    cl = np.array([x['c'] for x in b], float)
    hi = np.array([x['h'] for x in b], float)
    lo = np.array([x['l'] for x in b], float)
    a = max(0, i0 - 60)
    run = float(cl[i0] / cl[a] - 1) if cl[a] > 0 else 0.0
    seg_h, seg_l = hi[a:i0], lo[a:i0]
    mn = float(np.min(seg_l)) if len(seg_l) else 1.0
    box = float((np.max(seg_h) - mn) / mn) if len(seg_h) and mn > 0 else 9.0
    s = max(0, i0 - 20)
    g = cl[s + 1:i0 + 1] / np.maximum(1e-9, cl[s:i0]) - 1 if i0 > s else np.array([])
    nlim = int(np.sum(g > .095)) if len(g) else 0
    if run > .60 or nlim >= 2 or box > .60:
        tag = '加速末端'
    elif box <= .35 and run <= .30:
        tag = '压缩平台'
    else:
        tag = '普通'
    return dict(run=run, box=box, nlim=nlim, tag=tag)


def choose_cases(pre, post):
    pool = {}
    for c in pre['cases'] + pre.get('casesShape', []):
        pool[c['id']] = c
    rows = [(c, post[c['id']]) for c in pool.values() if c['id'] in post]
    # 剔除「大涨后 A 杀崩盘」型：T0 前是加速末端，不是压缩到极致再起
    bad = [r for r in rows if pre_shape(r[0])['tag'] == '加速末端']
    rows = [r for r in rows if pre_shape(r[0])['tag'] != '加速末端']
    print('前置结构：剔除加速末端 %d 题，剩余 %d 题' % (len(bad), len(rows)), flush=True)
    big = sorted([r for r in rows if r[1]['outcome'] == 'big'],
                 key=lambda r: -r[1]['r'])
    small = sorted([r for r in rows if r[1]['outcome'] == 'small'],
                   key=lambda r: -r[1]['r'])
    loss = sorted([r for r in rows if r[1]['outcome'] == 'loss'],
                  key=lambda r: r[1]['mfe'] if r[1]['mfe'] is not None else 9)
    after = sorted([r for r in rows if r[1]['mfeAfterExit'] and
                    (r[1]['mfe'] or 0) > 0.30],
                   key=lambda r: -(r[1]['mfe'] or 0))
    picks = []
    labels = []
    used = set()

    def take(group, n, label):
        got = 0
        # 稳定排序：压缩平台优先，组内仍按原 outcome 排序（大赢/止损幅度）
        ordered = sorted(group, key=lambda r: 0 if pre_shape(r[0])['tag'] == '压缩平台' else 1)
        for c, q in ordered:
            if c['id'] in used:
                continue
            # 至少 30 根前瞻 K 线，画出来才看得清后面那一波
            if q['barsAvail'] < 30:
                continue
            picks.append((c, q))
            labels.append(label)
            used.add(c['id'])
            got += 1
            if got >= n:
                break
        return got

    take(big, 2, '大赢 · 留住主升浪')
    take(small, 2, '小赢 · 移动止盈落袋')
    take(loss, 2, '干净止损 · 1R 亏掉')
    take(after, 2, '最高点在出场后 · 那段不属于这笔交易')
    if len(picks) < 8:
        take(sorted(rows, key=lambda r: -(r[1]['mfe'] or 0)), 8 - len(picks), '其他形态')
    return picks[:8], labels[:8]


def draw_single(c, q, label, path):
    pb, qb = decode(c['pre']), decode(q['post'])
    bars = pb + qb
    n0 = len(pb)
    x = np.arange(len(bars))
    closes = np.array([b['c'] for b in bars], float)
    highs = np.array([b['h'] for b in bars], float)
    lows = np.array([b['l'] for b in bars], float)
    ma20 = pd.Series(closes).rolling(20).mean().to_numpy()
    P, E = c['pivot'], c['entry']

    i0 = next((k for k, b in enumerate(pb) if b['d'] == c['d0'].replace('-', '')), max(0, n0 - 20))
    k_exit = n0 + q['hold'] - 1
    k_hi = n0 + q['mfeDay'] - 1

    fig, (ax, ax2) = plt.subplots(2, 1, figsize=(9.6, 5.0), sharex=True,
                                  gridspec_kw={'height_ratios': [3.4, 1]})
    fig.subplots_adjust(left=.075, right=.985, top=.885, bottom=.12, hspace=.06)
    span = float(np.nanmax(highs) - np.nanmin(lows)) or 1.0
    tiny = span * .0018
    for k, b in enumerate(bars):
        col = UP if b['c'] >= b['o'] else DOWN
        ax.vlines(k, b['l'], b['h'], color=col, lw=.72, zorder=2)
        ax.add_patch(Rectangle((k - .34, min(b['o'], b['c'])), .68,
                               max(abs(b['c'] - b['o']), tiny),
                               facecolor=col, edgecolor=col, lw=.4, zorder=3))
    ax.plot(x, ma20, color='#5b6b8c', lw=1.1, label='MA20', zorder=4)
    ax.axhline(P, color=ORANGE, ls='--', lw=1.2, label='前高 P / 止损 %.2f' % P, zorder=4)
    ax.axhline(E, color=BLUE, ls=':', lw=1.0, label='参考入场 E %.2f' % E, zorder=4)
    if q.get('trailLine'):
        ax.step(range(n0, n0+len(q['trailLine'])), q['trailLine'], where='mid',
                lw=1.2, color=PURPLE, label='当日有效保护线')
    ax.axvline(i0, color='#9aa4b2', ls=':', lw=1.0, zorder=1)
    ax.text(i0 + .6, np.nanmin(lows) + span * .02, 'T0 首破', fontsize=8, color='#666')
    ax.axvline(n0 - 1, color=BLUE, ls='--', lw=1.0, zorder=1)
    ax.scatter([n0 - 1], [E], marker='^', s=72, color=BLUE, zorder=6)
    ax.text(n0 - 1, E + span * .035, 'T1 收盘确认', fontsize=8, color=BLUE, ha='center')

    if 0 <= k_exit < len(bars):
        ax.scatter([k_exit], [q['exitPx']], marker='v', s=62, color=PURPLE, zorder=6)
        ax.text(k_exit, q['exitPx'] - span * .06, '出场 %s' % rr(q['r']),
                fontsize=8, color=PURPLE, ha='center')
    if 0 <= k_hi < len(bars):
        ax.scatter([k_hi], [highs[k_hi]], marker='*', s=95, color='#f0a500', zorder=7)
        note = '窗口最高 ' + pc(q['mfe']) + ('（出场后）' if q['mfeAfterExit'] else '')
        ax.text(k_hi, highs[k_hi] + span * .045, note, fontsize=8,
                color='#b07800', ha='center')

    ps = pre_shape(c)
    ax.set_title('%s %s · %s   ｜   前置结构：%s\n'
                 'T0 %s → T1 %s · 参考入场 %.2f / 止损 %.2f · 宽度 %s · 1R %.2f 元 · '
                 'T0 前 60 日 %s / 箱体 %s / 涨超 9.5%% 共 %d 次'
                 % (c['mkt'], c['sym'], label, ps['tag'], c['d0'], c['d1'],
                    E, P, pc(c['width']), E - P,
                    pc(ps['run']), pc(ps['box']), ps['nlim']), fontsize=10.5, pad=8)
    ax.legend(loc='upper left', fontsize=8, ncol=3, framealpha=.9)
    ax.set_ylabel('价格（统一复权坐标）', fontsize=9)
    ax.grid(alpha=.16, lw=.5)
    ax.set_xlim(-2, len(bars) + 2)
    pad = span * .12
    ax.set_ylim(np.nanmin(lows) - pad, np.nanmax(highs) + pad)

    vols = np.array([b['v'] for b in bars], float)
    ax2.bar(x, vols / max(1e-9, float(np.nanmax(vols))),
            color=[UP if b['c'] >= b['o'] else DOWN for b in bars], width=.7)
    ax2.set_ylabel('相对量', fontsize=9)
    ax2.grid(alpha=.18, lw=.5)
    ticks = list(range(0, len(bars), max(1, len(bars) // 7)))
    ax2.set_xticks(ticks)
    ax2.set_xticklabels([bars[k]['d'][4:6] + '/' + bars[k]['d'][6:] for k in ticks], fontsize=8)
    ax2.set_xlim(-2, len(bars) + 2)
    fig.savefig(path, dpi=150, facecolor='white')
    plt.close(fig)


def draw_overview(picks, labels, path):
    fig, axes = plt.subplots(2, 4, figsize=(16, 7.2))
    for idx, (ax, (c, q), label) in enumerate(zip(axes.ravel(), picks, labels)):
        pb, qb = decode(c['pre']), decode(q['post'])
        bars = pb + qb
        n0 = len(pb)
        cl = np.array([b['c'] for b in bars], float)
        ax.plot(np.arange(len(bars)), cl, color='#334155', lw=1.0)
        ax.axhline(c['pivot'], color=ORANGE, ls='--', lw=1.0)
        ax.axhline(c['entry'], color=BLUE, ls=':', lw=.9)
        ax.axvspan(0, n0 - 1, color='#eef3fb', alpha=.7, zorder=0)
        ax.axvline(n0 - 1, color=BLUE, ls='--', lw=.9)
        ax.scatter([n0 - 1], [c['entry']], marker='^', s=40, color=BLUE, zorder=5)
        ke = n0 + q['hold'] - 1
        if 0 <= ke < len(bars):
            ax.scatter([ke], [q['exitPx']], marker='v', s=34, color=PURPLE, zorder=5)
        kh = n0 + q['mfeDay'] - 1
        if 0 <= kh < len(bars):
            ax.scatter([kh], [bars[kh]['h']], marker='*', s=48, color='#f0a500', zorder=6)
        ax.set_title('%02d  %s %s\n%s' % (idx + 1, c['mkt'], c['sym'], label), fontsize=9)
        ax.text(.98, .04, '模拟 %s · 窗口最高 %s' % (rr(q['r']), pc(q['mfe'])),
                transform=ax.transAxes, ha='right', fontsize=8,
                color=PURPLE if q['r'] < 0 else UP)
        ax.set_xticks([])
        ax.grid(alpha=.15, lw=.4)
    fig.suptitle('修复口径 · 新案例总览（蓝色底 = 盲测段，竖虚线 = T1 买点，橙线 = 前高止损，▲ 收盘参考入场，▼ 模拟出场，★ 窗口最高）',
                 fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, .94])
    fig.savefig(path, dpi=150, facecolor='white')
    plt.close(fig)


def legacy_bank_gallery():
    pre = load_bank(os.path.join(WEBDATA, 'bank_pre_web.js'), '__BANK_PRE__')
    post = load_bank(os.path.join(WEBDATA, 'bank_post_web.js'), '__BANK_POST__')
    picks, labels = choose_cases(pre, post)
    print('题库版本 %s / 内置 %d + %d 题，挑出 %d 个案例'
          % (pre['meta']['dataVersion'], len(pre['cases']),
             len(pre.get('casesShape', [])), len(picks)), flush=True)

    lines = [
        '# 修复口径 · 新案例（2026-11-09）',
        '',
        '唯一母题：突破前高 → 缩量收缩回踩 → 3–5% 窄止损介入 → 后面有没有一定涨幅。',
        '',
        '这 8 道题**直接来自新的盘感模拟器题库**（`bank_pre_web.js` / `bank_post_web.js`，'
        '`dataVersion=%s`），价格是未复权真实成交价经纯乘性公司行动还原后的坐标；'
        '每张图都能在训练器里找到同一道题。' % pre['meta']['dataVersion'],
        '',
        '看图顺序：蓝色底是盲测段（T1 及之前），竖虚线是 T1 买点，橙色虚线是前高 P / 止损，'
        '▲ 买入、▼ 出场、★ 窗口内最高点。复盘时第一眼仍应看「模拟出场收益」，'
        '★ 若落在 ▼ 之后，那一段涨幅不属于这笔交易。',
        '',
        '**关于「大涨后 A 杀崩盘」**：上一版的 600759、603499 被撤下。'
        '600759 在 T0 前 60 日已涨 +160.7%、20 日内 8 次涨停、60 日箱体 183%；'
        '603499 在 T0 前 20 日 +34.2%、2 次涨停、箱体 49%。'
        '两题 T1 的缩量 / 波动压缩数值全部达标，但 T0 之前是加速末端、不是压缩平台，'
        '进场时买在尖顶右侧，后面是崩塌而不是再起。'
        '本版按「T0 前 60 日涨幅 > 60%、或 20 日内涨停 ≥ 2 次、或 60 日箱体 > 60%」标注「加速末端」并从案例中排除，'
        '优先挑「压缩平台」（箱体 ≤ 35%、60 日涨幅 ≤ 30%）。'
        '标签由 src/d55_pre_struct.py 用完整历史 adj 价格落盘到信号表与题库，案例、Word、训练器读同一份'
        '（旧版从 70 根盲测 K 线现算，T0 靠前时不足 60 根会低估前置涨幅）。'
        '默认题库仍是自然分布，训练器另提供可切换的「压缩平台」硬口径模式。',
        '',
        '![案例总览](figs/cases_v2_overview.png)',
        '',
        '| # | 类型 | 标的 | 前置结构 | T0 首破 | T1 买点 | 买点 E | 止损 P | 宽度 | 出场 | 模拟 R | 持仓内最高 | 窗口最高 |',
        '| --- | --- | --- | --- | --- | --- | ---: | ---: | ---: | --- | ---: | ---: | ---: |',
    ]
    for idx, ((c, q), label) in enumerate(zip(picks, labels), 1):
        fp = os.path.join(FIGS, 'case_v2_%02d.png' % idx)
        draw_single(c, q, label, fp)
        lines.append('| %02d | %s | %s %s | %s | %s | %s | %.2f | %.2f | %s | 第 %d 日%s | %s | %s | %s%s |'
                     % (idx, label, c['mkt'], c['sym'], pre_shape(c)['tag'], c['d0'], c['d1'],
                        c['entry'], c['pivot'], pc(c['width']), q['hold'],
                        {'trail': '触发保护线', 'time': '到期', 'open': '未结算'}[q['exit']],
                        rr(q['r']), pc(q['mfeHold']), pc(q['mfe']),
                        '（出场后）' if q['mfeAfterExit'] else ''))
    ov = os.path.join(FIGS, 'cases_v2_overview.png')
    draw_overview(picks, labels, ov)
    lines += [
        '',
        '## 逐题图',
        '',
    ]
    for idx, ((c, q), label) in enumerate(zip(picks, labels), 1):
        lines += [
            '### %02d · %s · %s %s' % (idx, label, c['mkt'], c['sym']),
            '',
            '![%02d %s](figs/case_v2_%02d.png)' % (idx, label, idx),
            '',
            'T1 条件：量比 %s · TR/ATR20 %s · ATR5/ATR20 %s（前三项为硬过滤）· width/ATR20 %s（仅参考）。'
            % (('%.2f' % c['feat']['volRatio']) if c['feat'].get('volRatio') is not None else '—',
               ('%.2f' % c['feat']['trRatio']) if c['feat'].get('trRatio') is not None else '—',
               ('%.2f' % c['feat']['atr5Ratio']) if c['feat'].get('atr5Ratio') is not None else '—',
               ('%.2f' % c['feat']['widthAtr']) if c['feat'].get('widthAtr') is not None else '—'),
            '',
            '前置结构：%s · T0 前 60 日 %s · 60 日箱体 %s · 20 日内涨超 9.5%% 共 %d 次。'
            % (pre_shape(c)['tag'], pc(pre_shape(c)['run']), pc(pre_shape(c)['box']),
               pre_shape(c)['nlim']),
            '',
        ]
    lines += [
        '---',
        '',
        '说明：模拟 R 按 15% 移动止盈 / 最长 60 日的固定规则计算，不含手续费、涨跌停、停复牌；'
        '它是训练器里的复盘量，不是实盘收益。案例只用于判断「这个定量信号给出的观察窗口长什么样」，'
        '不构成买入建议。',
        '',
    ]
    with open(os.path.join(FIX, 'CASES_V2.md'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines))
    print('案例图 8 张 + 总览 1 张 -> %s' % FIGS, flush=True)
    print('案例说明 -> %s' % os.path.join(FIX, 'CASES_V2.md'), flush=True)


def current_gallery():
    """Draw eight reproducible examples from the published strict-event dataset."""
    from pathlib import Path
    import d50_fix_price_base as d50
    import d53_rebuild_trainer_bank as bank
    from d55_pre_struct import struct_of
    root = Path(FIX)
    version = root/(root/'history_current.txt').read_text(encoding='utf-8').strip()
    data = pd.read_parquet(version/'signals_fixed.parquet')
    cases = data[data.strict & (data.bars_avail==60)].sample(n=8, random_state=20261201)
    end_dates = pd.read_parquet(version/'universe.parquet').set_index('sym')['last']
    counts = data[data.strict].groupby('d1').size()
    picks, labels = [], []
    out = version/'cases'
    out.mkdir(exist_ok=True)
    for number, (_, row) in enumerate(cases.iterrows(), 1):
        raw = d50.load_raw(row.mkt, row.sym, os.path.join(d50.RAW,row.mkt,row.sym+'.parquet'))
        raw = raw[raw.d <= end_dates[row.sym]]
        dates = list(raw.d)
        adj, _ = d50.build_adj(raw)
        run, box, jumps, tag = struct_of(adj, dates.index(row.d0))
        case, outcome = bank.build_case(row, bank.series_of(adj), dates, adj, row.sym, row.mkt,
                                        str(number), int(counts[row.d1]),
                                        dict(run=run,box=box,nlim=jumps,tag=tag))
        if abs(outcome['r']-row.r_trail) > .000051:
            raise ValueError('模拟出场与回测不符 '+row.sym)
        label = '严格首日 · 60 根完整窗口'
        draw_single(case,outcome,label,out/f'case_{number:02d}.png')
        picks.append((case,outcome))
        labels.append(label)
    draw_overview(picks,labels,out/'overview.png')
    print('回测案例已逐笔核对',out)


if __name__ == '__main__':
    if '--legacy-bank' in sys.argv:
        legacy_bank_gallery()
    else:
        current_gallery()
