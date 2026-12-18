# -*- coding: utf-8 -*-
"""d72 —— 纯随机 10 例 K 线案例（只读可视化，零统计、零口径改动）。

从 d71 主口径 1,311 笔 pass_clean 结构里等概率抽 n 笔，
不按结果、形态、涨幅、代码做任何挑选；唯一排除是历史判错的两只标的，
以及数据加载/日期定位失败时顺延补抽（会在报告里明写跳过数）。

输出：10 张三段图（K线+量+压缩指标）、2x5 总览图、HTML 画廊、清单 MD/JSON。
口径、默认信号池、Word、RESULT.md 一律不动。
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

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from PIL import Image, ImageDraw, ImageFont

plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei']
plt.rcParams['axes.unicode_minus'] = False

FIX = d50.OUT
IN_PQ = d71.OUT_PQ
OUT_JSON = os.path.join(FIX, 'random_cases.json')
OUT_MD = os.path.join(FIX, 'RANDOM_CASES.md')
OUT_HTML = os.path.join(FIX, 'RANDOM_CASES.html')
CASEDIR = os.path.join(FIX, 'figs', 'random_cases')
OVERVIEW = os.path.join(FIX, 'figs', 'random_cases_overview.png')

SEED = 202611132237
N = 10
EXCLUDE = {'603499', '600759'}          # 沿用 11/9 用户判错的两只「大涨后 A 杀崩盘」
ANCHORS = ('NRL', 'HL1', 'HL2')

UP, DN = '#d64545', '#2e9e6b'           # 中国市场习惯：涨红跌绿
BLUE, ORANGE, RED, GREY, PURPLE = '#4b8bf5', '#e8a13a', '#c0392b', '#8b98ab', '#7a6cf0'
GREEN = '#1f6f4a'


def pc(x, sign=True):
    """百分数格式化，NaN 显示 —。"""
    if x is None or not np.isfinite(float(x)):
        return '—'
    return ('%+.1f%%' if sign else '%.2f%%') % (100 * float(x))


def num(x, nd=2):
    if x is None or not np.isfinite(float(x)):
        return '—'
    return ('%.' + str(nd) + 'f') % float(x)


def case_tag(r):
    if int(r['case']) == 1:
        return '情况一 NRL 高于前高'
    if bool(r['above_pivot_at_entry']):
        return '情况二 已站回前高'
    return '情况二 仍在前高下'


def row_metrics(r, nm):
    pre = nm + '_85'
    rv = float(r['r_' + pre])
    hold = int(r['hold_' + pre])
    # stop_*_85 是「H=60 窗口内曾跌破止损线」的路径标记，
    # 不等于真实以止损价离场（可能在移动止盈出场之后才触线）。
    if np.isfinite(rv) and rv <= -1 + 1e-6:
        exit_tag = '止损出场'
    elif hold < 60:
        exit_tag = '移动止盈'
    else:
        exit_tag = '持有到期'
    return dict(
        width=float(r['w_' + nm]),
        touched=bool(r['stop_' + pre] > 0),
        exit=exit_tag,
        realized=float(r['mfe_' + pre]),
        pnl=float(r['pnl_' + pre]),
        hold=hold,
    )


def draw_case(r, adj, dates, i, j, n):
    q = adj['c'][j]
    o, h, l, c, v = (adj[k] / q for k in ('o', 'h', 'l', 'c', 'v'))
    w0 = max(0, i - 20)
    w1 = min(len(c) - 1, j + 28)
    x = np.arange(w0, w1 + 1)

    P = r['pivot'] / q
    NRL, HL1, HL2, E = (r[k] / q for k in ('nrl', 'hl1', 'hl2', 'entry'))
    ks = [int(r['nrl_k']), int(r['hl1_k']), int(r['hl2_k'])]
    ls = [NRL, HL1, HL2]

    fig, (ax, axv, axc) = plt.subplots(
        3, 1, figsize=(10.6, 6.7), sharex=True,
        gridspec_kw={'height_ratios': [3.2, .85, 1.0]})

    # ---- K 线 ----
    for k in x:
        col = UP if c[k] >= o[k] else DN
        ax.plot([k, k], [l[k], h[k]], color=col, lw=.7, zorder=2)
        ax.add_patch(Rectangle(
            (k - .34, min(o[k], c[k])), .68,
            max(abs(c[k] - o[k]), (h[k] - l[k]) * .012),
            facecolor=col, edgecolor=col, zorder=3))
    ax.axvspan(ks[0], j, color=BLUE, alpha=.065, zorder=0)
    ax.axvspan(j, min(j + 20, w1), color='#f2c14e', alpha=.10, zorder=0)
    ax.axhline(P, color=GREY, ls='--', lw=1.1, zorder=4,
               label='前高 P %.2f' % P)
    ax.axhline(NRL, color=RED, ls='-', lw=1.7, zorder=5,
               label='NRL 止损 %.2f（宽 %.2f%%）' % (NRL, 100 * r['w_NRL']))
    ax.axhline(HL1, color=ORANGE, ls='-.', lw=1.2, zorder=5,
               label='HL1 %.2f（宽 %.2f%%）' % (HL1, 100 * r['w_HL1']))
    ax.axhline(HL2, color=BLUE, ls='--', lw=1.8, zorder=5,
               label='HL2 窄止损 %.2f（宽 %.2f%%）' % (HL2, 100 * r['w_HL2']))
    ax.axvline(i, color=PURPLE, ls='-.', lw=1.1, zorder=4, label='T0 突破')
    ax.axvline(j, color=GREEN, ls=':', lw=1.2, zorder=4)
    ax.plot(ks, ls, color=BLUE, lw=1.3, ls='--', marker='o', ms=5.5,
            zorder=6, label='低点抬高 NRL→HL1→HL2')
    for k, y, t, dy in zip(ks, ls, ANCHORS, (-15, 7, 7)):
        if w0 <= k <= w1:
            ax.annotate(t, (k, y), xytext=(3, dy), textcoords='offset points',
                        fontsize=8, color=RED if t == 'NRL' else BLUE,
                        fontweight='bold' if t == 'NRL' else 'normal')
    ax.plot(j, E, marker='^', ms=11, color=GREEN, zorder=8)
    ax.annotate('进场', (j, E), xytext=(5, 12), textcoords='offset points',
                fontsize=8.5, color=GREEN, fontweight='bold')
    ax.text((ks[0] + j) / 2, .965, '盘整 / 缩量收缩区',
            transform=ax.get_xaxis_transform(), ha='center', va='top',
            fontsize=7.5, color=BLUE)
    ax.text(min(j + 10, w1), .965, '进场后 20 日',
            transform=ax.get_xaxis_transform(), ha='center', va='top',
            fontsize=7.5, color='#a07c1f')

    mN, mH = row_metrics(r, 'NRL'), row_metrics(r, 'HL2')
    ax.set_title(
        '#%02d  %s · T0 %s → 进场 %s ｜ %s\n'
        '进场日 量/20日均量 %.2f · TR/ATR20 %.2f · ATR5/ATR20 %.2f · 箱体后半/前半 %.2f\n'
        '真实持有吃到：NRL %s → HL2 %s ｜ 20日路径最高 %s'
        % (n, str(r['sym']), r['d0'], r['d1'], case_tag(r),
           r['vol_ratio'], r['tr_ratio'], r['atr5_ratio'], r['box_shrink'],
           pc(mN['realized']), pc(mH['realized']), pc(r['mfe20'])),
        fontsize=9.2, pad=5)
    ax.set_ylabel('相对进场价', fontsize=8)
    ax.legend(loc='upper left', fontsize=6.6, ncol=2, framealpha=.9)
    ax.grid(alpha=.16, lw=.5)
    ax.set_xlim(w0 - .8, w1 + .8)

    # ---- 量 ----
    vmax = max(float(np.nanmax(v[x])), 1)
    vol20 = pd.Series(v).rolling(20).mean().to_numpy()
    axv.bar(x, v[x] / vmax, color=[UP if c[k] >= o[k] else DN for k in x], width=.66)
    axv.plot(x, vol20[x] / vmax, color=PURPLE, lw=1.0)
    axv.set_ylabel('相对量', fontsize=7.5)
    axv.grid(alpha=.16, lw=.5)

    # ---- 压缩指标 ----
    trr, a5r, vr = d68.compress_series(adj)
    axc.plot(x, trr[x], color=BLUE, lw=1.0, label='TR/ATR20')
    axc.plot(x, a5r[x], color=ORANGE, lw=1.0, label='ATR5/ATR20')
    axc.plot(x, vr[x], color='#8a63d2', lw=.9, alpha=.9, label='量/20日均量')
    axc.axhline(.70, color=BLUE, ls='--', lw=.8, alpha=.7)
    axc.axhline(.85, color=ORANGE, ls='--', lw=.8, alpha=.7)
    axc.axhline(.75, color='#8a63d2', ls=':', lw=.8, alpha=.7)
    axc.axvline(j, color=GREEN, lw=1.0, alpha=.8)
    axc.set_ylim(0, min(3.0, max(2.0, float(np.nanmax(vr[x])) * 1.2)))
    axc.set_ylabel('压缩指标', fontsize=7.5)
    axc.legend(loc='upper left', fontsize=6.5, ncol=3, framealpha=.9)
    axc.grid(alpha=.16, lw=.5)
    step = max(1, (w1 - w0) // 6)
    ticks = list(range(w0, w1 + 1, step))
    axc.set_xticks(ticks)
    axc.set_xticklabels([str(dates[k])[5:] for k in ticks], fontsize=7.5)
    fig.subplots_adjust(left=.085, right=.985, top=.82, bottom=.08, hspace=.08)
    return fig


def metrics_table(r):
    rows = []
    for nm in ANCHORS:
        m = row_metrics(r, nm)
        rows.append(
            '<tr><td><b>%s</b></td><td>%s</td><td>%s</td><td>%s</td><td>%s</td>'
            '<td>%s</td><td>%d</td></tr>'
            % (nm, pc(m['width'], sign=False), '是' if m['touched'] else '否', m['exit'],
               pc(m['realized']), pc(m['pnl']), m['hold']))
    return ('<table class="m"><tr><th>止损锚</th><th>宽度</th><th>60日触线</th>'
            '<th>真实出场</th><th>持有期内最大涨幅</th><th>同仓位净收益</th><th>持有根数</th></tr>'
            + ''.join(rows) + '</table>')


def make_overview(files, cards):
    """2x5 缩略总览，白底、每格带编号与代码。"""
    tw, th = 520, 350
    pad, head = 10, 26
    cols = 5
    rows = (len(cards) + cols - 1) // cols
    canvas = Image.new('RGB', (cols * (tw + pad) + pad,
                               rows * (th + head + pad) + pad), '#fafbfc')
    draw = ImageDraw.Draw(canvas)
    fp = 'C:/Windows/Fonts/msyh.ttc'
    font = ImageFont.truetype(fp, 15) if os.path.exists(fp) else ImageFont.load_default()
    for k, (p, c) in enumerate(zip(files, cards)):
        im = Image.open(p).convert('RGB')
        im.thumbnail((tw, th))
        cx = pad + (k % cols) * (tw + pad)
        cy = pad + (k // cols) * (th + head + pad)
        draw.text((cx + 4, cy), '#%02d  %s  %s → %s' % (c['n'], c['sym'], c['d0'], c['d1']),
                  fill='#222', font=font)
        canvas.paste(im, (cx + (tw - im.width) // 2, cy + head))
    canvas.save(OVERVIEW, dpi=(115, 115))
    return OVERVIEW


def make_html(cards, seed, skipped):
    parts = [
        '<!doctype html><meta charset="utf-8"><title>随机 10 例 · 回踩压缩形态</title>',
        '<style>body{font-family:"Microsoft YaHei",sans-serif;background:#fafbfc;color:#222;'
        'margin:24px;max-width:1180px}h1{font-size:20px}h2{font-size:15px;margin-top:26px}'
        'p{font-size:13px;line-height:1.7;color:#444}'
        '.card{background:#fff;border:1px solid #e3e6ea;border-radius:8px;padding:12px;margin:14px 0}'
        'img{width:100%}.t{font-size:13px;color:#555;margin-bottom:6px}'
        'table.m{border-collapse:collapse;width:100%;font-size:12px;margin-top:8px}'
        'table.m th,table.m td{border:1px solid #e6e9ed;padding:4px 8px;text-align:center}'
        'table.m th{background:#f4f6f9;color:#555}</style>',
        '<h1>纯随机 %d 例 · 突破前高 → 缩量收缩回踩 → 三个抬高底 → 进场</h1>' % len(cards),
        '<p><b>抽样方式：</b>从 d71 主口径 1,311 笔 <code>pass_clean</code> 结构中等概率无放回抽 %d 笔，'
        '固定种子 <code>%d</code>；<b>不按涨跌、是否被扫、形态干净度、代码、日期做任何筛选</b>。'
        '仅沿用既有约定排除 603499 / 600759 两只历史判错标的；数据加载或日期定位失败时顺延补抽，'
        '本轮跳过 <b>%d</b> 笔。想换一批可传 <code>--seed</code> 重跑。</p>'
        % (len(cards), seed, skipped),
        '<p><b>读图：</b>灰虚线 = 被突破的前高 P；红实线 = NRL（宽止损）；橙点划线 = HL1；'
        '蓝虚线 = <b>HL2（最后的低点，窄止损）</b>；蓝圆点连线 = NRL→HL1→HL2 低点抬高；'
        '绿色三角 = 进场。三段依次为 K 线 / 成交量 / 压缩指标（TR/ATR20、ATR5/ATR20、量/20日均量）。'
        '「持有期内最大涨幅」是带止损真实出场路径内吃到过的最大涨幅，'
        '与「20 日路径最高」不是一回事。表中「60日触线」是路径标记'
        '（窗口内曾跌破该止损线），<b>不等于真实以止损价离场</b> —— '
        '可能先被移动止盈出场、之后才触线，所以另给一列「真实出场」。</p>',
        '<p>⚠️ 这 %d 例只是<b>看形态</b>用的随机样本，不是筛选结果，也不是策略成绩单；'
        '表里的数字只用于给每例定位，<b>不可据此读胜率</b>。</p>' % len(cards),
    ]
    for c in cards:
        parts.append('<div class="card"><div class="t">#%02d  %s · %s → %s ｜ %s</div>'
                     '<img src="data:image/png;base64,%s">%s</div>'
                     % (c['n'], c['sym'], c['d0'], c['d1'], c['tag'], c['b64'], c['tbl']))
    with open(OUT_HTML, 'w', encoding='utf-8') as f:
        f.write('\n'.join(parts))


def make_md(cards, seed, skipped, pool_size):
    s = [
        '# 随机 10 例 K 线案例（d72 · 只读）',
        '',
        '**抽样**：d71 主口径 `pass_clean` %d 笔，等概率无放回抽 %d 笔，种子 `%d`；'
        '不按结果/形态/代码/日期筛选，仅排除 603499 / 600759，'
        '加载失败顺延 %d 笔。换一批：`--seed <整数>`。' % (pool_size, len(cards), seed, skipped),
        '',
        '**读图**：灰虚线前高 P、红实线 NRL、橙点划线 HL1、蓝虚线 **HL2 窄止损**；'
        '三段 = K 线 / 量 / 压缩指标。「HL2 吃到」为真实持有期内最大涨幅（含止损），'
        '「20日路径」不含止损。',
        '',
        '| # | 代码 | T0 | 进场 | 形态 | NRL宽 | HL1宽 | HL2宽 | NRL吃到 | HL2吃到 | HL2出场 | 20日路径 |',
        '|---|---|---|---|---|---|---|---|---|---|---|---|',
    ]
    for c in cards:
        r = c['row']
        mH = row_metrics(r, 'HL2')
        s.append('| %02d | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s |'
                 % (c['n'], c['sym'], c['d0'], c['d1'], c['tag'],
                    pc(r['w_NRL'], False), pc(r['w_HL1'], False), pc(r['w_HL2'], False),
                    pc(r['mfe_NRL_85']), pc(r['mfe_HL2_85']), mH['exit'], pc(r['mfe20'])))
    s += [
        '',
        '## 处置',
        '',
        '纯可视化轮次：**零统计、零口径改动**。默认 2,181 笔 / 42.32% / R 0.1202 / 名单变化 0；'
        'Word、每日流程、`RESULT.md`、`HL2_STOP.md` 均未动。随机样本不可读胜率。',
        '',
    ]
    with open(OUT_MD, 'w', encoding='utf-8') as f:
        f.write('\n'.join(s))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seed', type=int, default=SEED)
    ap.add_argument('--n', type=int, default=N)
    ap.add_argument('--no-overview', action='store_true')
    args = ap.parse_args()

    d = pd.read_parquet(IN_PQ)
    pool = d[~d.sym.astype(str).isin(EXCLUDE)].reset_index(drop=True)
    rng = np.random.default_rng(args.seed)
    order = rng.permutation(len(pool))
    files = {(m, s): fp for m, s, fp in d50.file_list()}
    os.makedirs(CASEDIR, exist_ok=True)

    cards, pngs, skipped = [], [], 0
    for idx in order:
        if len(cards) >= args.n:
            break
        r = pool.iloc[int(idx)]
        fp = files.get((r.mkt, str(r.sym)))
        info = d68.load_one((r.mkt, str(r.sym)), fp) if fp else None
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
        fig = draw_case(r, adj, dates, i, j, n)
        out = os.path.join(CASEDIR, 'case_%02d.png' % n)
        fig.savefig(out, dpi=115)
        plt.close(fig)
        with open(out, 'rb') as f:
            b64 = base64.b64encode(f.read()).decode('ascii')
        cards.append(dict(n=n, sym=str(r.sym), d0=str(r.d0), d1=str(r.d1),
                          tag=case_tag(r), b64=b64, tbl=metrics_table(r),
                          row=r, src_idx=int(idx)))
        pngs.append(out)

    make_html(cards, args.seed, skipped)
    make_md(cards, args.seed, skipped, len(pool))
    if not args.no_overview:
        make_overview(pngs, cards)

    manifest = dict(seed=args.seed, n=len(cards), pool=len(pool), skipped=skipped,
                    exclude=sorted(EXCLUDE), source=os.path.basename(IN_PQ),
                    picks=[dict(n=c['n'], src_idx=c['src_idx'], sym=c['sym'],
                                d0=c['d0'], d1=c['d1'], tag=c['tag'],
                                width={a: row_metrics(c['row'], a)['width'] for a in ANCHORS},
                                realized={a: row_metrics(c['row'], a)['realized'] for a in ANCHORS},
                                touched={a: row_metrics(c['row'], a)['touched'] for a in ANCHORS},
                                exit={a: row_metrics(c['row'], a)['exit'] for a in ANCHORS},
                                mfe20=float(c['row']['mfe20'])) for c in cards])
    with open(OUT_JSON, 'w', encoding='utf-8') as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2, default=float)

    print('[d72] pool=%d picked=%d skipped=%d seed=%d' %
          (len(pool), len(cards), skipped, args.seed))
    print('[d72] wrote', OUT_JSON, OUT_MD, OUT_HTML, CASEDIR, OVERVIEW)
    for c in cards:
        mH = row_metrics(c['row'], 'HL2')
        print('  #%02d %s %s→%s HL2宽 %.2f%% 吃到 %+.1f%% %s(触线%s)' %
              (c['n'], c['sym'], c['d0'], c['d1'],
               100 * c['row']['w_HL2'], 100 * c['row']['mfe_HL2_85'],
               mH['exit'], '是' if mH['touched'] else '否'))


if __name__ == '__main__':
    main()
