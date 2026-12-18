# -*- coding: utf-8 -*-
"""
d52 — 生成「开盘前关注标的」Word 文档（纯标准库 OOXML，无需 python-docx）

v3（2026-11-09）：**参数化 + 可 import 复用**。
  - 顶层只定义函数，import 不会生成文件；`build_docx(sel, ctx)` 由每日一键脚本 `d57` 调用。
  - `python d52_make_watch_docx.py` 单独运行仍按旧行为生成 11/9 文档，向后兼容。
  - 所有日期、候选数、输出路径、图目录都从 ctx 传入，不再写死。
  - 新增只读的「前置结构（新定义）」标签（d56 的收敛平台分类），不筛掉任何候选。

文档形式：全部候选都列、7 条件「实测 / 阈值 / ✓✗」+「N/7 满足」、
四段图（K线 / 成交量 / MACD / ATR 压缩）、每只给条件性买入与止损建议。

依据：00_fix/watchlist_1109.json + 00_fix/summary.json（单独运行时）
"""
from watch_rules import observation_state, price_band
import os
import io
import json
import time
import html
import zipfile
import datetime
import xml.dom.minidom as md

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

BASE = r'E:\00_programing\A股数据\research\pullback_strength'
OUT = os.path.join(BASE, '00_fix')
FIGS = os.path.join(OUT, 'figs')
DOCX = r'C:\Users\003905\WorkBuddy\Claw\2026-11-09_关注标的.docx'
NAMES_FILE = os.path.join(OUT, 'names_cache.json')

# 内置兜底简称；每日新候选可在 00_fix/names_cache.json 里补，缺名字不影响生成
DEFAULT_NAMES = {
    '600419': '天润乳业', '601166': '兴业银行', '600732': '爱旭股份',
    '600715': '文投控股', '600020': '中原高速', '300426': '华智数媒',
    '603728': '鸣志电器', '301190': '善水科技', '688608': '恒玄科技',
    '688360': '德马科技', '300315': '掌趣科技', '301000': '肇民科技',
}
CONDS = ['pull', 'above', 'vol', 'tr', 'atr5', 'width', 'strict']
CN = {
    'pull': '期间确有回踩（最低价跌破 T0 收盘）',
    'above': '收盘仍站在前高 P 之上',
    'vol': '缩量：量 ≤ 0.75×20 日均量',
    'tr': '波动压缩：TR ≤ 0.70×ATR20',
    'atr5': '波动压缩：ATR5 ≤ 0.85×ATR20',
    'width': '窄止损：距前高 3–5%',
    'strict': '真回踩：T1 收盘 < T0 收盘',
}
SHORT = {
    'pull': '期间回踩', 'above': '站上前高', 'vol': '缩量',
    'tr': 'TR 压缩', 'atr5': 'ATR5 压缩', 'width': '窄止损 3–5%', 'strict': '收盘真回踩',
}

plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei']
plt.rcParams['axes.unicode_minus'] = False


def load_names():
    d = dict(DEFAULT_NAMES)
    if os.path.exists(NAMES_FILE):
        with open(NAMES_FILE, encoding='utf-8') as f:
            d.update(json.load(f))
    symbols = os.path.join(BASE, '..', '..', 'pipeline', 'lists', 'stocks.csv')
    if os.path.exists(symbols):
        listed = pd.read_csv(symbols, dtype={'raw': str}, usecols=['raw', 'name']).dropna()
        d.update(zip(listed.raw.str.zfill(6), listed.name))
    return d


def name_of(sym, names):
    return (names or {}).get(str(sym)) or str(sym)


def arrays(bs):
    o = np.array([b[1] for b in bs], float)
    h = np.array([b[2] for b in bs], float)
    l = np.array([b[3] for b in bs], float)
    c = np.array([b[4] for b in bs], float)
    v = np.array([b[5] for b in bs], float)
    return o, h, l, c, v


def calc(bs):
    """与盘感训练器 utils/kline_web.js::indicators 同源，只用当日及之前数据。"""
    o, h, l, c, v = arrays(bs)
    pc = np.roll(c, 1)
    pc[0] = c[0]
    tr = np.maximum(h - l, np.maximum(np.abs(h - pc), np.abs(l - pc)))
    S = pd.Series
    atr20 = S(tr).rolling(20).mean().to_numpy()
    atr5 = S(tr).rolling(5).mean().to_numpy()
    vol20 = S(v).rolling(20).mean().to_numpy()
    ma20 = S(c).rolling(20).mean().to_numpy()
    e12 = S(c).ewm(span=12, adjust=False).mean().to_numpy()
    e26 = S(c).ewm(span=26, adjust=False).mean().to_numpy()
    dif = e12 - e26
    dea = S(dif).ewm(span=9, adjust=False).mean().to_numpy()
    hist = 2 * (dif - dea)
    safe = lambda a, b: np.divide(a, b, out=np.full_like(a, np.nan, dtype=float), where=b > 0)
    return dict(o=o, h=h, l=l, c=c, v=v, ma20=ma20, dif=dif, dea=dea, hist=hist,
                vol20=vol20, trr=safe(tr, atr20), a5r=safe(atr5, atr20),
                vr=safe(v, vol20))


def pre_shape(x, wps):
    """T0 前置结构 v1：优先读 d55 落盘结果；缺文件时用 bars 现算兜底。"""
    key = '%s|%s' % (x['sym'], str(x['d0'])[:10])
    if key in (wps or {}):
        p = wps[key]
        return dict(run=float(p['run']), box=float(p['box']),
                    nlim=int(p['nlim']), tag=str(p['tag']))
    bs = x['bars']
    dates = [b[0] for b in bs]
    o, h, l, c, v = arrays(bs)
    i0 = dates.index(x['d0']) if x['d0'] in dates else max(0, len(bs) - 20)
    a = max(0, i0 - 60)
    run = float(c[i0] / c[a] - 1) if c[a] > 0 else 0.0
    seg_h, seg_l = h[a:i0], l[a:i0]
    mn = float(np.min(seg_l)) if len(seg_l) else 1.0
    box = float((np.max(seg_h) - mn) / mn) if len(seg_h) and mn > 0 else 9.0
    s = max(0, i0 - 20)
    g = c[s + 1:i0 + 1] / np.maximum(1e-9, c[s:i0]) - 1 if i0 > s else np.array([])
    nlim = int(np.sum(g > .095)) if len(g) else 0
    if run > .60 or nlim >= 2 or box > .60:
        tag = '加速末端'
    elif box <= .35 and run <= .30:
        tag = '压缩平台'
    else:
        tag = '普通'
    return dict(run=run, box=box, nlim=nlim, tag=tag)


def v2_shape(x, v2):
    """T0 前置结构新定义（d56）：只读参考标签，不筛掉候选。"""
    key = '%s|%s' % (x['sym'], str(x['d0'])[:10])
    p = (v2 or {}).get(key)
    if not p:
        return '—'
    return str(p.get('tag', '—'))


def pc(x):
    return ('+' if x >= 0 else '') + '%.1f%%' % (x * 100)


def cond_rows(x):
    """7 项条件：实测值 / 阈值 / 是否通过（以扫描结果 cond 为准）。"""
    P, E, c0 = x['pivot'], x['entry'], x['close_t0']
    bs = x['bars']
    dates = [b[0] for b in bs]
    o, h, l, c, v = arrays(bs)
    i0 = dates.index(x['d0']) if x['d0'] in dates else max(0, len(bs) - 2)
    i1 = dates.index(x['d1']) if x['d1'] in dates else len(bs) - 1
    win = l[i0 + 1:i1 + 1] if i1 > i0 else np.array([l[-1]])
    minlow = float(np.min(win)) if len(win) else float(l[-1])
    f = x['cond']
    rows = [
        ('① 期间确有回踩', '区间最低 %.2f / T0 收盘 %.2f' % (minlow, c0), '最低价 < T0 收盘', f['pull']),
        ('② 收盘仍站前高之上', '观察日收盘 %.2f' % E, '> P = %.2f' % P, f['above']),
        ('③ 缩量 量/20日均量', '%.2f' % x['vol_ratio'], '≤ 0.75', f['vol']),
        ('④ 波动压缩 TR/ATR20', '%.2f' % x['tr_ratio'], '≤ 0.70', f['tr']),
        ('⑤ 波动压缩 ATR5/ATR20', '%.2f' % x['atr5_ratio'], '≤ 0.85', f['atr5']),
        ('⑥ 窄止损 距前高', '%.2f%%' % (x['width'] * 100), '3% ≤ w < 5%', f['width']),
        ('⑦ 真回踩 观察日/T0 收盘', '%.2f / %.2f' % (E, c0), '< T0 收盘', f['strict']),
    ]
    return rows


def draw(x, path, ctx):
    bs = x['bars']
    dates = [b[0] for b in bs]
    d = calc(bs)
    o, h, l, c, v = d['o'], d['h'], d['l'], d['c'], d['v']
    P, E, d0 = x['pivot'], x['entry'], x['d0']
    lo, hi = price_band(P, x['close_t0'])
    ps = pre_shape(x, ctx.get('wps'))
    tag2 = v2_shape(x, ctx.get('v2'))
    names = ctx.get('names') or {}
    up, dn = '#d64545', '#2e9e6b'
    cols = [up if c[i] >= o[i] else dn for i in range(len(bs))]
    xpos = np.arange(len(bs))
    i0 = dates.index(d0) if d0 in dates else None

    fig, (ax, axv, axm, axc) = plt.subplots(
        4, 1, figsize=(9.2, 7.7), sharex=True,
        gridspec_kw={'height_ratios': [3.15, .78, 1.05, 1.05]})
    fig.subplots_adjust(left=.075, right=.985, top=.925, bottom=.075, hspace=.11)

    for i in range(len(bs)):
        ax.plot([i, i], [l[i], h[i]], color=cols[i], lw=.72, zorder=2)
        ax.add_patch(Rectangle((i - .33, min(o[i], c[i])), .66,
                               max(abs(c[i] - o[i]), (h[i] - l[i]) * .012),
                               facecolor=cols[i], edgecolor=cols[i], zorder=3))
    ax.plot(xpos, d['ma20'], color='#4b8bf5', lw=1.2, label='MA20', zorder=4)
    state = observation_state(x)
    if lo <= hi and i0 is not None:
        ax.fill_between([i0, len(bs)-1], lo, hi, color='#4b8bf5', alpha=.16,
                        label='可行收盘价 %.2f–%.2f' % (lo, hi))
        if lo == hi:
            ax.hlines(lo, i0, len(bs)-1, color='#4b8bf5', lw=1.2)
    if x.get('pivot_date') in dates:
        ax.scatter([dates.index(x['pivot_date'])], [P], marker='D', color='#b37a24',
                   s=19, zorder=5, label='60 日前高来源')
    ax.scatter([len(bs)-1], [E], color='#233650', s=22, zorder=5,
               label='确认日收盘' if state=='当日首次确认' else '观察日收盘')
    ax.axhline(P, color='#e8a13a', ls='--', lw=1.3, label='前高 P / 止损 %.2f' % P)
    ax.axhline(E, color='#8b98ab', ls=':', lw=1.05, label='截止日收盘 %.2f' % E)
    if i0 is not None:
        ax.axvline(i0, color='#7a6cf0', ls='-.', lw=1.1, label='T0 突破 %s' % d0)
    ax.set_title('%s %s · 近 %d 交易日（截至 %s）｜7 项满足 %d 项｜前置结构：%s / %s\n'
                 '%s · 截至 T0 的 60 日涨幅 %s / 箱体 %s / 20 日涨幅超 9.5%% 共 %d 次'
                 % (x['sym'], name_of(x['sym'], names), len(bs), ctx['cut'],
                    x['ncond'], ps['tag'], tag2,
                    state, pc(ps['run']), pc(ps['box']), ps['nlim']), fontsize=10.5, pad=7)
    ax.legend(loc='upper left', fontsize=7.5, ncol=2, framealpha=.9)
    ax.grid(alpha=.18, lw=.5)
    ax.set_ylabel('价格（截止日坐标）', fontsize=8.5)

    vmax = np.nanmax(v) if np.isfinite(v).any() else 1
    axv.bar(xpos, v / max(vmax, 1), color=cols, width=.66)
    axv.plot(xpos, d['vol20'] / max(vmax, 1), color='#7a6cf0', lw=1.0, label='20 日均量')
    axv.set_ylabel('相对量', fontsize=8.5)
    axv.grid(alpha=.18, lw=.5)
    axv.legend(loc='upper left', fontsize=7.5, framealpha=.9)

    mac = np.nan_to_num(d['hist'], nan=0.0)
    axm.bar(xpos, mac, color=[up if q >= 0 else dn for q in mac], width=.66, alpha=.75)
    axm.plot(xpos, d['dif'], color='#4b8bf5', lw=1.0, label='DIF')
    axm.plot(xpos, d['dea'], color='#e08a1e', lw=1.0, label='DEA')
    axm.axhline(0, color='#98a2b3', lw=.8)
    axm.set_ylabel('MACD', fontsize=8.5)
    axm.grid(alpha=.18, lw=.5)
    axm.legend(loc='upper left', fontsize=7.5, ncol=3, framealpha=.9)
    axm.text(.99, .04, 'DIF %.3f · DEA %.3f · 柱 %+.3f' % (d['dif'][-1], d['dea'][-1], mac[-1]),
             transform=axm.transAxes, ha='right', fontsize=7.5, color='#475467')

    axc.plot(xpos, d['trr'], color='#4b8bf5', lw=1.0, label='TR/ATR20')
    axc.plot(xpos, d['a5r'], color='#e08a1e', lw=1.0, label='ATR5/ATR20')
    axc.plot(xpos, d['vr'], color='#8a63d2', lw=.9, alpha=.85, label='量/20日均量')
    axc.axhline(.70, color='#4b8bf5', ls='--', lw=.8, alpha=.7)
    axc.axhline(.85, color='#e08a1e', ls='--', lw=.8, alpha=.7)
    axc.axhline(.75, color='#8a63d2', ls=':', lw=.8, alpha=.7)
    axc.axhspan(0, .70, color='#2e9e6b', alpha=.055, zorder=0)
    axc.set_ylim(0, max(2.0, float(np.nanmax([d['vr'][20:],d['a5r'][20:],d['trr'][20:]]))*1.1))
    axc.set_ylabel('压缩指标', fontsize=8.5)
    axc.grid(alpha=.18, lw=.5)
    axc.legend(loc='upper left', fontsize=7.5, ncol=3, framealpha=.9)
    axc.text(.99, .04, '末值 %.2f / %.2f / %.2f · 阈值 0.70 / 0.85 / 0.75'
             % (d['trr'][-1], d['a5r'][-1], d['vr'][-1]),
             transform=axc.transAxes, ha='right', fontsize=7.5, color='#475467')

    if i0 is not None:
        for a in (axv, axm, axc):
            a.axvline(i0, color='#7a6cf0', ls='-.', lw=.9, alpha=.75)
    step = max(1, len(bs) // 6)
    ticks = list(range(0, len(bs), step))
    axc.set_xticks(ticks)
    axc.set_xticklabels([dates[i][5:] for i in ticks], fontsize=8)
    axc.set_xlim(-1, len(bs))
    fig.savefig(path, dpi=150, facecolor='white')
    plt.close(fig)


# ---------------- OOXML ----------------
W = 'http://schemas.openxmlformats.org/wordprocessingml/2006/main'
R = 'http://schemas.openxmlformats.org/officeDocument/2006/relationships'
WP = 'http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing'
A = 'http://schemas.openxmlformats.org/drawingml/2006/main'
PIC = 'http://schemas.openxmlformats.org/drawingml/2006/picture'
EMU = 914400


def esc(t):
    return html.escape(str(t), quote=True)


def run(text, size=21, bold=False, color=None):
    rpr = '<w:rPr><w:rFonts w:ascii="Arial" w:hAnsi="Arial" w:eastAsia="Microsoft YaHei"/>'
    if bold:
        rpr += '<w:b/>'
    if color:
        rpr += '<w:color w:val="%s"/>' % color
    rpr += '<w:sz w:val="%d"/><w:szCs w:val="%d"/></w:rPr>' % (size, size)
    return '<w:r>%s<w:t xml:space="preserve">%s</w:t></w:r>' % (rpr, esc(text))


def p(text='', size=21, bold=False, color=None, after=110, align=None, indent=None):
    ppr = '<w:pPr>'
    if align:
        ppr += '<w:jc w:val="%s"/>' % align
    if indent:
        ppr += '<w:ind w:left="%d"/>' % indent
    ppr += '<w:spacing w:after="%d" w:line="300" w:lineRule="auto"/></w:pPr>' % after
    return '<w:p>%s%s</w:p>' % (ppr, run(text, size, bold, color) if text else '')


def image_p(rid, w_in=6.3, h_in=5.27):
    cx, cy = int(w_in * EMU), int(h_in * EMU)
    return ('<w:p><w:pPr><w:jc w:val="center"/><w:spacing w:after="120"/></w:pPr><w:r><w:drawing>'
            '<wp:inline distT="0" distB="0" distL="0" distR="0"><wp:extent cx="%d" cy="%d"/>'
            '<wp:docPr id="%d" name="Kline"/><a:graphic><a:graphicData uri="%s">'
            '<pic:pic><pic:nvPicPr><pic:cNvPr id="0" name="kline.png"/><pic:cNvPr/></pic:nvPicPr>'
            '<pic:blipFill><a:blip r:embed="%s"/><a:stretch><a:fillRect/></a:stretch></pic:blipFill>'
            '<pic:spPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="%d" cy="%d"/></a:xfrm>'
            '<a:prstGeom prst="rect"><a:avLst/></a:prstGeom></pic:spPr></pic:pic>'
            '</a:graphicData></a:graphic></wp:inline></w:drawing></w:r></w:p>') % (
        cx, cy, int(rid.replace('rId', '')) + 100, PIC, rid, cx, cy)


BD = ('<w:tblBorders>' + ''.join(
    '<w:%s w:val="single" w:sz="4" w:color="D6DEE8"/>' % k
    for k in ['top', 'left', 'bottom', 'right', 'insideH', 'insideV']) + '</w:tblBorders>')


def grid(header, rows, widths, font=17):
    """通用表格；rows 为 [(cells, marks)]，marks 为 True/False/None 用于着色。"""
    cols = ''.join('<w:gridCol w:w="%d"/>' % w for w in widths)

    def tr(cells, head=False, marks=None):
        s = '<w:tr>'
        for k, (w, txt) in enumerate(zip(widths, cells)):
            shd = '<w:shd w:val="clear" w:color="auto" w:fill="EEF3FB"/>' if head else ''
            mk = marks[k] if marks else None
            col = '1F3864' if head else ('1B7F4B' if mk is True else ('B42318' if mk is False else None))
            bold = head or mk is True
            s += ('<w:tc><w:tcPr><w:tcW w:w="%d" w:type="dxa"/>%s</w:tcPr>%s</w:tc>'
                  % (w, shd, p(txt, size=font, bold=bold, color=col, after=20)))
        return s + '</w:tr>'

    out = ['<w:tbl><w:tblPr><w:tblW w:w="%d" w:type="dxa"/>%s</w:tblPr><w:tblGrid>%s</w:tblGrid>'
           % (sum(widths), BD, cols), tr(header, head=True)]
    for cells, marks in rows:
        out.append(tr(cells, marks=marks))
    out.append('</w:tbl>')
    return ''.join(out) + p('', after=60)


def kv(rows):
    return grid(['项目', '数值'], [([k, v], None) for k, v in rows], [2700, 6938], font=19)


def build_docx(sel, ctx):
    """生成一份关注标的 Word。

    sel: 候选 dict 列表（与 watchlist_1109.json 的 list 元素同结构）
    ctx: as_of / cut / total / confirmed / strict_n / universe / docx_path /
         figdir / names / wps / v2 / top_n
    返回 dict(path, entries, images, watchlist)
    """
    names = ctx.get('names') or load_names()
    wps = ctx.get('wps') or {}
    v2 = ctx.get('v2') or {}
    figdir = ctx.get('figdir') or FIGS
    os.makedirs(figdir, exist_ok=True)
    as_of = ctx['as_of']
    cut = ctx['cut']
    a_dt = datetime.date.fromisoformat(as_of)
    wk = '一二三四五六日'[a_dt.weekday()]
    short = '%d/%d' % (a_dt.month, a_dt.day)
    ctx = dict(ctx, names=names, wps=wps, v2=v2)

    is_multi = bool(ctx.get('multi_mode'))
    draw_fn = draw_multi if is_multi else draw
    for i, x0 in enumerate(sel, 1):
        draw_fn(x0, os.path.join(figdir, 'w%d.png' % i), ctx)

    body = build_multi_body(sel, ctx, as_of, wk, short) if is_multi else build_classic_body(sel, ctx, as_of, wk, short)
    return _write_word_zip(sel, body, ctx, names, wps, v2, figdir, is_multi)


def _fmt_num(val, digits=2):
    """安全格式化浮点数，非有限值返回短横线而不产生 nan。"""
    try:
        fv = float(val)
        return ('%%.%df' % digits) % fv if np.isfinite(fv) else '—'
    except (TypeError, ValueError):
        return '—'


def _fmt_pct(val, digits=1, signed=False):
    """安全格式化百分比（val 为小数比例），非有限值返回短横线。"""
    try:
        fv = float(val)
        if not np.isfinite(fv):
            return '—'
        fmt = ('%%+.%df%%%%' if signed else '%%.%df%%%%') % digits
        return fmt % (fv * 100.0)
    except (TypeError, ValueError):
        return '—'


def draw_multi(x, path, ctx):
    """绘制多形态 4 段诊断图（K线+介入带/止损/+1.5R减半位、相对量、MACD、ATR与量能压缩）。"""
    bs = x['bars']
    dates = [b[0] for b in bs]
    d = calc(bs)
    o, h, l, c, v = d['o'], d['h'], d['l'], d['c'], d['v']
    ma60 = pd.Series(c).rolling(60).mean().to_numpy()
    card = x['card']
    up, dn = '#d64545', '#2e9e6b'
    cols = [up if c[i] >= o[i] else dn for i in range(len(bs))]
    xpos = np.arange(len(bs))
    anchor_d = x.get('anchor_date')
    i0 = dates.index(anchor_d) if anchor_d in dates else None

    fig, (ax, axv, axm, axc) = plt.subplots(
        4, 1, figsize=(9.2, 7.7), sharex=True,
        gridspec_kw={'height_ratios': [3.15, .78, 1.05, 1.05]})
    fig.subplots_adjust(left=.075, right=.985, top=.905, bottom=.075, hspace=.11)

    for i in range(len(bs)):
        ax.plot([i, i], [l[i], h[i]], color=cols[i], lw=.72, zorder=2)
        ax.add_patch(Rectangle((i - .33, min(o[i], c[i])), .66,
                               max(abs(c[i] - o[i]), (h[i] - l[i]) * .012),
                               facecolor=cols[i], edgecolor=cols[i], zorder=3))

    ax.plot(xpos, d['ma20'], color='#4b8bf5', lw=1.2, label='MA20', zorder=4)
    if np.isfinite(ma60).any():
        ax.plot(xpos, ma60, color='#98a2b3', lw=1.0, ls='--', label='MA60', zorder=3)

    x_left = max(0, len(bs) - 16)
    ax.fill_between([x_left, len(bs) - 1], card['buy_lo'], card['buy_hi'],
                    color='#2e9e6b', alpha=.14, zorder=1,
                    label='次日低波介入 %.2f–%.2f' % (card['buy_lo'], card['buy_hi']))
    ax.axhline(x['piv'], color='#7a6cf0', ls='--', lw=1.1,
               label='枢轴/前高 %.2f' % x['piv'])
    ax.axhline(x['stop'], color='#d92d20', ls='-', lw=1.35,
               label='%s止损 %.2f (%.1f%%)' % (x['stop_type'], x['stop'], x['w'] * 100.0))

    max_h = float(np.nanmax(h)) if np.isfinite(h).any() else float(x['close'])
    if card['tp1'] <= max(max_h * 1.15, float(x['close']) * 1.15):
        ax.axhline(card['tp1'], color='#e08a1e', ls=':', lw=1.2,
                   label='+1.5R减半 %.2f' % card['tp1'])
    if i0 is not None:
        ax.axvline(i0, color='#7a6cf0', ls='-.', lw=1.05, label='形态锚点 %s' % anchor_d)
    ax.scatter([len(bs) - 1], [x['close']], color='#1F3864', s=24, zorder=6,
               label='截止收盘 %.2f' % x['close'])

    st_flag = '就绪' if x['ready'] else '观察'
    title_1 = '%s %s [%s] · %s｜%s %.1f分｜%s（强度 %.0f%%）' % (
        x['sym'], x['name'], x['limit_tag'], x['pat_name'],
        st_flag, x['score'], x['sector'], x['sec_pct'])
    title_2 = '60日RS %s · ATR%% %s · 趋势 %d/4 · 前置：%s · 30万 %d股 / 50万 %d股' % (
        _fmt_pct(x['rs60'], 1, signed=True), _fmt_pct(x['atrp'], 2), x['s_tr'],
        x['pre_tag'], card['plan30']['shares'], card['plan50']['shares'])
    ax.set_title(title_1 + '\n' + title_2, fontsize=9.8, pad=7)
    ax.legend(loc='upper left', fontsize=7.2, ncol=2, framealpha=.9)
    ax.grid(alpha=.18, lw=.5)
    ax.set_ylabel('价格（复权）', fontsize=8.5)

    vmax = np.nanmax(v) if np.isfinite(v).any() else 1.0
    axv.bar(xpos, v / max(vmax, 1.0), color=cols, width=.66)
    axv.plot(xpos, d['vol20'] / max(vmax, 1.0), color='#7a6cf0', lw=1.0, label='20 日均量')
    axv.set_ylabel('相对量', fontsize=8.5)
    axv.grid(alpha=.18, lw=.5)
    axv.legend(loc='upper left', fontsize=7.5, framealpha=.9)

    mac = np.nan_to_num(d['hist'], nan=0.0)
    axm.bar(xpos, mac, color=[up if q >= 0 else dn for q in mac], width=.66, alpha=.75)
    axm.plot(xpos, d['dif'], color='#4b8bf5', lw=1.0, label='DIF')
    axm.plot(xpos, d['dea'], color='#e08a1e', lw=1.0, label='DEA')
    axm.axhline(0, color='#98a2b3', lw=.8)
    axm.set_ylabel('MACD', fontsize=8.5)
    axm.grid(alpha=.18, lw=.5)
    axm.legend(loc='upper left', fontsize=7.5, ncol=3, framealpha=.9)
    axm.text(.99, .04, 'DIF %s · DEA %s · 柱 %s' % (
        _fmt_num(d['dif'][-1], 3), _fmt_num(d['dea'][-1], 3), _fmt_num(mac[-1], 3)),
        transform=axm.transAxes, ha='right', fontsize=7.5, color='#475467')

    axc.plot(xpos, d['trr'], color='#4b8bf5', lw=1.0, label='TR/ATR20')
    axc.plot(xpos, d['a5r'], color='#e08a1e', lw=1.0, label='ATR5/ATR20')
    axc.plot(xpos, d['vr'], color='#8a63d2', lw=.9, alpha=.85, label='量/20日均量')
    axc.axhline(.80, color='#4b8bf5', ls='--', lw=.8, alpha=.7)
    axc.axhline(.90, color='#e08a1e', ls='--', lw=.8, alpha=.7)
    axc.axhline(.82, color='#8a63d2', ls=':', lw=.8, alpha=.7)
    axc.axhspan(0, .80, color='#2e9e6b', alpha=.055, zorder=0)
    c_vals = np.concatenate([d['vr'][20:], d['a5r'][20:], d['trr'][20:]])
    c_max = float(np.nanmax(c_vals)) if np.isfinite(c_vals).any() else 2.0
    axc.set_ylim(0, max(2.0, c_max * 1.1))
    axc.set_ylabel('压缩指标', fontsize=8.5)
    axc.grid(alpha=.18, lw=.5)
    axc.legend(loc='upper left', fontsize=7.5, ncol=3, framealpha=.9)
    axc.text(.99, .04, '末值 TR %s / A5 %s / 量比 %s' % (
        _fmt_num(d['trr'][-1], 2), _fmt_num(d['a5r'][-1], 2), _fmt_num(d['vr'][-1], 2)),
        transform=axc.transAxes, ha='right', fontsize=7.5, color='#475467')

    if i0 is not None:
        for a in (axv, axm, axc):
            a.axvline(i0, color='#7a6cf0', ls='-.', lw=.9, alpha=.75)
    step = max(1, len(bs) // 6)
    ticks = list(range(0, len(bs), step))
    axc.set_xticks(ticks)
    axc.set_xticklabels([dates[i][5:] for i in ticks], fontsize=8)
    axc.set_xlim(-1, len(bs))
    fig.savefig(path, dpi=150, facecolor='white')
    plt.close(fig)


def build_multi_body(sel, ctx, as_of, wk, short):
    """生成多形态并列 + 30-50万百股起跳实战作战单正文。"""
    cut = ctx['cut']
    env = ctx.get('market_env') or {}
    reg = ctx.get('regression') or {}
    names = ctx.get('names') or {}
    pc_map = env.get('pat_counts') or {}
    sc_map = env.get('sel_counts') or {}
    top_secs = env.get('top_sectors') or []
    sec_text = '、'.join('%s(%+.1f%%/%d只)' % (s, r, n) for s, r, n in top_secs) or '暂无'

    body = []
    body.append(p('%s（周%s）开盘前 · 多形态定量作战单' % (as_of, wk),
                  size=36, bold=True, color='1F3864', after=60))
    body.append(p('多形态并列选股（A 旗形 + B VCP + C 强势回踩）· 晚间盘前一次生成（盘中不更新）· 数据截止 %s 收盘 · 生成于 %s'
                  % (cut, time.strftime('%Y-%m-%d %H:%M')),
                  size=18, color='667085', after=200))

    # 一、市场温度计
    body.append(p('一、市场温度计与今日仓位总纲', size=26, bold=True, color='1F3864', after=90))
    b1 = env.get('breadth_1d', 0.0)
    b3 = env.get('breadth_3d', 0.0)
    env_lbl = env.get('env_label', '—')
    env_adv = env.get('env_advice', '按单笔 0.50% 风险定仓')
    body.append(kv([
        ('全市场站上 MA20 宽度', '近 1 日 %.1f%% ｜ 近 3 日均值 %.1f%%（有效样本 %d 只）' % (
            b1, b3, env.get('universe', ctx.get('universe', 0)))),
        ('市场环境判定与总仓建议', '%s — %s' % (env_lbl, env_adv)),
        ('20 日行业强度前 5', sec_text),
        ('多形态筛选汇总', '全市场多形态合格 %d 只（就绪 %d 只｜A:%d B:%d C:%d）→ 今日精选 %d 只（A:%d B:%d C:%d｜含 ST %d 只）' % (
            env.get('total_qualified', 0), env.get('ready_count', 0),
            pc_map.get('A', 0), pc_map.get('B', 0), pc_map.get('C', 0),
            len(sel), sc_map.get('A', 0), sc_map.get('B', 0), sc_map.get('C', 0),
            env.get('st_count', 0))),
        ('经典基线同期口径', '经典单形态全市场突破 %d 条 / 唯一候选 %d 只（同期保存在 watch_%s.json）' % (
            ctx.get('total', 0), ctx.get('eligible', 0), cut)),
    ]))

    # 二、多形态内涵、已证伪结构排除与 30-50 万账户回归摘要
    body.append(p('二、多形态选股内涵、历史证伪与 30–50 万账户回归', size=26, bold=True, color='1F3864', after=90))
    body.append(kv([
        ('形态 A · 突破回踩紧旗形', '前 60 日高点突破后 1–20 日缩量缩波回踩，解耦温和突破死锁（未放远离前高时自动切至前高平台紧支撑），且强制要求突破以来真有回踩并剔除尖顶加速末端 A 杀风险（止损宽 2.2%–7.5%）。'),
        ('形态 B · 枢轴右肩 VCP 收敛', '左肩振幅 6%–28%、近 6 日波动相对前 20 日萎缩至 ≤0.58 倍、近 5 日量/50 日均量 ≤0.85 且收盘紧贴枢轴下方 -5.2%..+0.4%，止损设于右肩 6 日收敛低点。'),
        ('形态 C · 强势趋势回踩企稳', '60 日动量 ≥+14% 且 MA20>MA60 稳步上行，自 20 日高点温和回踩 2.5%–14% 回到 MA20 附近后缩量下影企稳，捕捉主升段二次上车点。'),
        ('已证伪排除的低点抬高', '① 2026-11-20 核验：仅要求低点抬高（A2）无平顶枢轴时，20 日收盘正率反降至 44.84%（原 46.97%）、均值退至 -1.59%（冲高回落陷阱）；② 2026-11-13 核验：NRL→HL1→HL2 贴线收紧止损致扫损率高达 90.4%，砍飞 45%+ 真赢家。两者均已彻底排除。'),
        ('标的覆盖：弹性 + 低波 + ST', '评分向活跃弹性成长股（ATR% 2.6%–6.2%、高 60 日 RS）适度倾斜，同时保留高纯度低波收敛股与 ST 股（ST 明确标注 5%/20% 涨跌幅，作战卡自动按 50% 风险预算与 50% 单仓上限折半计算）。'),
        ('作战卡定仓口径（晚间一次算好）', '按 30 万（最多 4 仓）与 50 万（最多 5 仓）并行给出 100 股起跳（688 科创 200 股起）股数与买卖触发区；次日任意时间按区间与止损守位执行，盘中无需重新跑脚本。'),
    ]))

    accts = reg.get('accounts') or {}
    if accts:
        acct_rows = []
        for k, lbl in [
            ('30w_4_confirm', '30万(4仓)·守位企稳买'),
            ('50w_5_confirm', '50万(5仓)·守位企稳买'),
            ('30w_4_open', '30万(4仓)·开盘盲买'),
            ('50w_5_open', '50万(5仓)·开盘盲买'),
        ]:
            a = accts.get(k) or {}
            if a.get('trades', 0) > 0:
                acct_rows.append(([
                    lbl, str(a['trades']), '%.1f%%' % a['win_pct'],
                    '%+.0f元' % a['net_pnl'], '%+.1f%%' % a['net_ret_pct'],
                    '%.1f%%' % a['max_dd_pct'], '%+.0f元' % a['ex25_pnl'],
                    '%d股/%.0f元' % (a['med_shares'], a['med_pos_yuan']),
                ], [None, None, None, a['net_pnl'] > 0, a['net_ret_pct'] > 0, None, a['ex25_pnl'] > 0, None]))
        if acct_rows:
            body.append(p('2023-01 至 2026-11 真实百股起跳现金账户回归（已扣万 2.5 佣金含最低 5 元、千 0.5 印花税及双边 0.10% 滑点，含 T+1 限制）：',
                          size=18, color='475467', after=60))
            body.append(grid(
                ['账户 / 执行模式', '笔数', '胜率', '累计净盈亏', '收益率', '最大回撤', '去2025盈亏', '中位股数/仓位'],
                acct_rows, [2500, 620, 740, 1180, 820, 900, 1180, 1698], font=15))

        el = reg.get('elastic_vs_lowvol') or {}
        if el:
            el_parts = ['%s（%d笔｜先到+2R %.1f%%｜3日破位 %.1f%%｜净%+.3fR｜均涨幅%+.2f%%）' % (
                bk, ev['n'], ev['p2R_pct'], ev['early_pct'], ev['r_split'], ev['ret_pct'])
                for bk, ev in el.items()]
            body.append(p('2017–2026 波动分层实证：' + '；'.join(el_parts) + '。两者各有优势，故盘前清单并行保留。',
                          size=18, color='475467', after=140))

    # 三、今日多形态精选总表
    body.append(p('三、今日多形态精选总表（共 %d 只，按就绪度与综合分排序）' % len(sel),
                  size=26, bold=True, color='1F3864', after=90))
    ov_rows = []
    for i, x in enumerate(sel, 1):
        cd = x['card']
        p30, p50 = cd['plan30'], cd['plan50']
        st_lbl = '就绪 %.1f' % x['score'] if x['ready'] else '观察 %.1f' % x['score']
        attr_lbl = '%s·%s' % (x['sector'][:6], 'ST' if x['is_st'] else ('20%' if x['is_20'] else '10%'))
        ov_rows.append(([
            str(i), x['sym'], x['name'] or name_of(x['sym'], names),
            x['pat_name'], st_lbl, attr_lbl,
            '%.2f–%.2f' % (cd['buy_lo'], cd['buy_hi']),
            '%.2f(%.1f%%)' % (x['stop'], x['w'] * 100.0),
            '%d / %d股' % (p30['shares'], p50['shares']),
        ], [None, None, None, None, True if x['ready'] else None,
            False if x['is_st'] else None, None, None, None]))
    body.append(grid(
        ['#', '代码', '简称', '主形态', '状态/分', '板块/属性', '次日介入区', '止损(宽)', '30万/50万股数'],
        ov_rows, [360, 780, 920, 1460, 780, 1280, 1340, 1080, 1638], font=14))

    # 四、逐标的多形态深度解析与 30-50 万作战卡
    body.append(p('四、逐标的多形态解析与 30–50 万作战卡', size=26, bold=True, color='1F3864', after=90))
    for i, x in enumerate(sel, 1):
        cd = x['card']
        p30, p50 = cd['plan30'], cd['plan50']
        nm = x['name'] or name_of(x['sym'], names)
        also = ('｜兼备形态：%s' % '、'.join(x.get('also_pats', []))) if x.get('also_pats') else ''
        st_txt = '【已就绪】' if x['ready'] else '【观察待触发】'
        body.append(p('%d. %s %s［%s］· %s %s（%.1f 分）｜%s（强度 %.0f%%）%s' % (
            i, x['sym'], nm, x['limit_tag'], x['pat_name'], st_txt, x['score'],
            x['sector'], x['sec_pct'], also),
            size=23, bold=True, color='1F3864', after=60))
        body.append(image_p('rId%d' % (10 + i)))

        if x['pat_code'] == 'B':
            comp_str = '右肩缩比 %s ｜ 5/50日量 %s ｜ 量比 %s ｜ TR比 %s' % (
                _fmt_num(x['shrink'], 2), _fmt_num(x['dry50'], 2),
                _fmt_num(x['vr'], 2), _fmt_num(x['trr'], 2))
        elif x['pat_code'] == 'A':
            comp_str = '回踩全段量比 %s / 波幅比 %s ｜ 末日量比 %s ｜ TR比 %s ｜ ATR5比 %s' % (
                _fmt_num(x['v_pull'], 2), _fmt_num(x['r_pull'], 2),
                _fmt_num(x['vr'], 2), _fmt_num(x['trr'], 2), _fmt_num(x['a5r'], 2))
        else:
            comp_str = '3日均量/20日 %s ｜ 末日量比 %s ｜ TR比 %s ｜ ATR5比 %s' % (
                _fmt_num(x['v_pull'], 2), _fmt_num(x['vr'], 2),
                _fmt_num(x['trr'], 2), _fmt_num(x['a5r'], 2))

        det_rows = [
            (['形态诊断摘要', '%s（锚点 %s）' % (x['summary_note'], x['anchor_date'])], [None, True if x['ready'] else None]),
            (['关键参考价位', '收盘 %.2f 元 ｜ 枢轴/前高 %.2f 元 ｜ 止损 %.2f 元（%s）' % (
                x['close'], x['piv'], x['stop'], x['stop_type'])], None),
            (['风险宽度与 1R', '距止损 %.2f%%（%.2f ATR）｜ 每股 1R = %.2f 元 ｜ +1.5R 减半位 %.2f 元' % (
                x['w'] * 100.0, x['watr'], cd['rps'], cd['tp1'])], None),
            (['弹性与趋势质地', '60日RS %s ｜ ATR%% %s ｜ 趋势持续性 %d/4 ｜ 距MA20 %s ｜ 20日均额 %.2f 亿' % (
                _fmt_pct(x['rs60'], 1, signed=True), _fmt_pct(x['atrp'], 2),
                x['s_tr'], _fmt_pct(x['pos20'], 1, signed=True), x['amt20'] / 1e8)], None),
            (['压缩纯度指标', comp_str], None),
            (['前置结构与风险标记', '%s（T0 前 60 日 %s / 箱体 %s / 近 20 日超 9.5%% 共 %d 次）｜ %s' % (
                x['pre_tag'], _fmt_pct(x['run60_pre'], 1, signed=True),
                _fmt_pct(x['box60_pre'], 1), x['nlim20'], x['limit_tag'])],
             [None, False if (x['pre_tag'] == '加速末端' or x['is_st']) else None]),
        ]
        body.append(grid(['定量维度', '实测与结构特征'], det_rows, [2300, 7338], font=17))

        card_rows = [
            (['建议买入股数（%d 股起）' % x['lot_min'],
              '%d 股' % p30['shares'], '%d 股' % p50['shares']],
             [None, True if p30['shares'] > 0 else False, True if p50['shares'] > 0 else False]),
            (['预计占用资金（占比）',
              '%.0f 元（占 %.1f%%）' % (p30['amount'], p30['pos_pct']),
              '%.0f 元（占 %.1f%%）' % (p50['amount'], p50['pos_pct'])], None),
            (['满损 1R 预算（实际）',
              '%.0f 元（占 %.2f%%）' % (p30['risk_yuan'], p30['risk_pct']),
              '%.0f 元（占 %.2f%%）' % (p50['risk_yuan'], p50['risk_pct'])], None),
            (['单仓上限与特殊说明',
              '上限 %.0f 元%s' % (p30['slot_cap'], (' · ' + p30['note']) if p30['note'] else ''),
              '上限 %.0f 元%s' % (p50['slot_cap'], (' · ' + p50['note']) if p50['note'] else '')], None),
        ]
        body.append(grid(
            ['作战卡项目（%s）' % cd['env_label'], '30 万账户（最多 4 仓）', '50 万账户（最多 5 仓）'],
            card_rows, [2300, 3669, 3669], font=17))

        body.append(p('▶ %s 介入触发：%s' % (short, cd['trigger_text']),
                      size=19, bold=True, color='1F3864', indent=160, after=50))
        body.append(p('▶ 止损与分段止盈：%s' % cd['exit_text'],
                      size=19, indent=160, after=110))
        if x['is_st']:
            body.append(p('⚠ ST 风险提示：该股为 %s，流动性与连续一字风险较高；以上作战卡已自动按单仓与风险预算 50%% 折半处理，若次日一字跌停或放量破位严禁补仓。'
                          % x['limit_tag'], size=18, color='B42318', indent=160, after=120))
        elif x['pre_tag'] == '加速末端':
            body.append(p('⚠ 前置加速提示：近期涨幅或大阳频次偏高（%s），若次日高开过多或放量滞涨，优先等回落企稳而非追高。'
                          % x['pre_tag'], size=18, color='B42318', indent=160, after=120))

    # 五、次日执行纪律清单
    body.append(p('五、%s 次日盘前与盘中执行纪律（晚间版直用）' % short,
                  size=26, bold=True, color='1F3864', after=90))
    for bullet in [
        '□ 环境先于个股：以本文第一部分近 3 日市场宽度与红/黄/绿市总仓上限为准，不因单只形态好看突破总仓位约束。',
        '□ 守位不追高：次日盘中或临近尾盘跌至低波介入区且不破止损时再介入；高开或脉冲突破追高上限以上直接放弃，历史回归显示守位企稳买显著优于盲目开盘追进。',
        '□ 严守 T+1 与百股起跳：买入当日不可卖出，故开盘即跌破止损的标的绝不伸手接刀；买日盘中有效破位则在次日开盘竞价无条件离场。',
        '□ +1.5R 兑现减半推保本：可卖之后触及 +1.5R 目标先兑现一半锁定收益，余仓止损上移至买入成本保本，用 10 日线或 12% 移动回撤跟踪主升利润。',
        '□ 人工复核特殊事件：下单前 1 分钟在行情软件核对次日无停牌、除权除息、退市警示或重大利空公告，并按实时开盘价微调百股手数。',
    ]:
        body.append(p(bullet, size=19, indent=160, after=50))
    body.append(p('', after=100))

    # 六、边界（保留自动化验收关键字）
    body.append(p('六、边界', size=26, bold=True, color='1F3864', after=90))
    body.append(p('· 本文件与作战卡仅用于盘前主观交易的定量结构筛选与仓位尺度辅助，不构成任何投资建议、证券买卖邀约或收益承诺；历史回归结果基于已发生的后复权真实价格尺度回溯，不代表未来必然盈利。',
                  size=19, after=50))
    body.append(p('· 信号基于每日盘后闭合日线生成，盘中不实时刷新；交易执行受 A 股 T+1、涨跌停板（10%/20%/ST 5%）、停复牌、盘口流动性与滑点影响。',
                  size=19, after=50))
    body.append(p('· 若 %s 开盘即有效跌破对应止损位或超过追高上限，对应标的作战卡当日自动失效。' % short,
                  size=19, after=80))
    return body


def build_classic_body(sel, ctx, as_of, wk, short):
    """生成经典单形态 Word 正文（向后兼容 classic 模式与历史基线验收）。"""
    cut = ctx['cut']
    names = ctx['names']
    wps = ctx['wps']
    v2 = ctx['v2']
    body = []
    body.append(p('%s（周%s）开盘前 · 关注标的' % (as_of, wk),
                  size=36, bold=True, color='1F3864', after=60))
    body.append(p('严格首日口径 v4 · 数据截止 %s 收盘 · 生成于 %s'
                  % (cut, time.strftime('%Y-%m-%d %H:%M')),
                  size=18, color='667085', after=220))

    body.append(p('一、结论', size=26, bold=True, color='1F3864', after=90))
    body.append(p('实际扫描 %d 只。共有 %d 条突破记录；当日首次确认 %d 只，本页列示 %d 只。'
                  % (ctx['universe'],ctx['total'],ctx['confirmed'],len(sel)), after=100))
    if 'denominator' in ctx:
        body.append(p('行情分母 %d 只，有突破记录 %d 只，可继续观察或首次确认 %d 只。每只选取一个锚点，全部记录见同期 JSON。'
                      % (ctx['denominator'],ctx['symbols'],ctx['eligible']), after=110))
    body.append(p('图分 4 段：K 线 / 成交量 / MACD / ATR 压缩（TR/ATR20、ATR5/ATR20、量比 + 三条阈值线）；'
                  '并给两版「T0 前置结构」只读标签，用来区分压缩平台、收敛平台与大涨后的加速末端，'
                  '两版标签都不筛掉任何候选。', after=110))
    if 'stats' in ctx:
        stats = ctx['stats']
        lower, upper = stats['target_before_stop20']
        body.append(p('冻结历史严格信号 %d 笔。确认日收盘起算，20 日曾上涨 10%% 的比例 %.2f%%；'
                      '先到目标且未先跌破前高的比例 %.2f%%–%.2f%%。未扣费用。'
                      % (stats['n'],100*stats['hit20']['>=10%'],100*lower,100*upper), after=180))

    body.append(p('二、口径（简要）', size=26, bold=True, color='1F3864', after=90))
    body.append(kv([
        ('价格坐标', '未复权真实价 + 公司行动纯乘性还原；所有百分比都在可成交价格尺度上'),
        ('T0 首破', '收盘站上前 60 日最高价，且昨日收盘未站上（已修正锚点错位）'),
        ('回踩', 'T0 后 1–25 日内，期间最低价跌破 T0 收盘、但始终 ≥ 前高 P；T1 收盘 < T0 收盘'),
        ('缩量 / 压缩', 'T1 量 ≤ 0.75×20 日均量；TR ≤ 0.70×ATR20；ATR5 ≤ 0.85×ATR20'),
        ('窄止损', '3% ≤ (T1 收盘 − P)/T1 收盘 < 5%；失效位为 P，实际退出受跳空及可售限制'),
        ('前置结构 v1', '加速末端 = 60 日涨幅>60% / 20 日内涨幅超 9.5% 至少 2 次 / 箱体>60%；压缩平台 = 箱体≤35% 且涨幅≤30%'),
        ('前置结构 v2（只读）', '收敛平台 = 波动在收敛 + 箱体在收缩 + 平台停留 + 非加速末端；定义与增益见 PRE_STRUCT_V2.md'),
        ('剔除', '突破前 60 根至观察日收盘比值低于 0.72 或高于 1.38；未更新到 %s 的股票' % cut),
    ]))
    body.append(p('图中价格为定点前复权坐标；近 90 日内若无公司行动即为真实成交价。红涨绿跌。',
                  size=18, color='667085', after=200))

    body.append(p('三、前 %d 只候选总表（按满足项排序）' % len(sel),
                  size=26, bold=True, color='1F3864', after=90))
    sum_rows = []
    for i, x in enumerate(sel, 1):
        miss = '、'.join(SHORT[k] for k in CONDS if not x['cond'][k]) or '无'
        ps = pre_shape(x, wps)
        sum_rows.append(([str(i), x['sym'], name_of(x['sym'], names), '%d/7' % x['ncond'],
                          '%.2f%%' % (x['width'] * 100), ps['tag'], v2_shape(x, v2), miss],
                         [None, None, None,
                          x['ncond'] >= 5, 0.03 <= x['width'] < 0.05,
                          ps['tag'] == '压缩平台', None, None]))
    body.append(grid(['#', '代码', '简称', '满足', '距前高', '结构 v1', '结构 v2', '待补齐条件'],
                     sum_rows, [440, 980, 1150, 700, 980, 1100, 1100, 3188], font=15))
    body.append(p('注：「加速末端」= T0 之前已有大涨/多次大幅上涨，属于大涨后 A 杀风险区，不是压缩到极致再起；'
                  '两版结构标签都只是提示，不改变条件的通过与否，也不筛掉候选。',
                  size=18, color='667085', after=180))

    body.append(p('四、逐个标的', size=26, bold=True, color='1F3864', after=90))
    for i, x in enumerate(sel, 1):
        P, E, c0 = x['pivot'], x['entry'], x['close_t0']
        lo, hi = price_band(P, x['close_t0'])
        ps = pre_shape(x, wps)
        miss = '、'.join(SHORT[k] for k in CONDS if not x['cond'][k]) or '无'
        body.append(p('%d. %s %s（%s）　·　%s（7 项满足 %d 项）'
                      % (i, x['sym'], name_of(x['sym'], names), x['mkt'], observation_state(x), x['ncond']),
                      size=24, bold=True, color='1F3864', after=70))
        body.append(image_p('rId%d' % (10 + i)))
        body.append(p('7 项条件逐项核对（截至 %s 收盘）' % cut, size=20, bold=True, after=50))
        cr = cond_rows(x)
        body.append(grid(['条件', '实测值', '阈值', '判定'],
                         [([a, b, cc, '✓' if ok else '✗'], [None, None, None, ok]) for a, b, cc, ok in cr],
                         [2900, 2800, 2100, 1838], font=17))
        body.append(grid(['项目', '数值'], [
            (['T0 突破日 / 突破收盘', '%s / %.2f' % (x['d0'], c0)], None),
            (['前高 P（止损位）', '%.2f' % P], None),
            (['截止日收盘（观察价）', '%.2f' % E], None),
            (['距前高 / 1R 风险', '%.2f%% / %.2f 元' % (x['width'] * 100, E - P)], None),
            (['前置结构 v1', '%s · T0 前 60 日 %s / 箱体 %s / 20 日涨幅超 9.5%% 共 %d 次'
              % (ps['tag'], pc(ps['run']), pc(ps['box']), ps['nlim'])], None),
            (['前置结构 v2（只读）', v2_shape(x, v2)], None),
            (['突破以来最高价至观察日收盘回撤', pc(x['pullback_from_peak']) if 'pullback_from_peak' in x else '—'], None),
            (['待补齐条件', miss], None),
        ], [2700, 6938], font=18))
        state = observation_state(x)
        body.append(p('状态 %s，突破后已过 %d 根，最多还可等 %d 根。' %
                      (state, x['days_wait'], max(0,25-x['days_wait'])), size=19, after=60))
        if lo <= hi:
            body.append(p('严格确认的可行收盘价为 %.2f 至 %.2f 元（按分取整，含两端）。量能和波幅也须在收盘时满足。'
                          % (lo, hi), size=19, after=60))
        body.append(p('前高 %.2f 元是形态失效位。下单前按实际可成交价重算风险宽度；跳空或当日不可卖会扩大实际亏损。'
                      % P, size=19, after=60))
        body.append(p('买入 / 止损建议（条件性）', size=20, bold=True, after=60))
        body.append(p('%s 收盘需同时满足：① 收盘落在 %.2f–%.2f（距 P 3–5%%）且低于 T0 收盘 %.2f；'
                      '② 收盘仍高于 %.2f；③ 量 ≤ 0.75×20 日均量、TR ≤ 0.70×ATR20、ATR5 ≤ 0.85×ATR20。'
                      % (short, lo, hi, c0, P), size=19, indent=180, after=60))
        body.append(p('若触发：买点 = %s 收盘；止损 = %.2f（前高，盘中跌破即离场，跳空按开盘价）；'
                      '按 T1 收盘估算 1R ≈ %.2f 元（%.2f%%），单笔风险据此控制。'
                      '若收盘跌破 %.2f 或放量下破，结构作废，放弃、不摊低。'
                      % (short, P, E - P, x['width'] * 100, P), size=19, indent=180, after=180))
        if ps['tag'] == '加速末端':
            body.append(p('⚠ 前置结构为加速末端：T0 之前已有大涨/多次大幅上涨，'
                          '即使数值条件补齐，也需自行判断是不是尖顶右侧，不属于「压缩到极致再起」。',
                          size=18, color='B42318', indent=180, after=160))

    body.append(p('五、统一触发清单（%s 收盘逐项核对）' % short, size=26, bold=True, color='1F3864', after=90))
    for k in CONDS:
        body.append(p('□ ' + CN[k], size=19, indent=180, after=40))
    body.append(p('', after=120))
    body.append(p('六、边界', size=26, bold=True, color='1F3864', after=90))
    body.append(p('· 本文件是配合主观交易的定量观察信号，不是买入推荐、不是实盘净值；'
                  '涨幅分布、对照组和前置结构增量分析见 00_fix/history_current.txt 所指版本的 RESULT.md。', size=19, after=50))
    body.append(p('· 未校验涨跌停、停复牌、ST、可售数量、公司行动公告与资金流水；'
                  '开盘前请用行情软件与发行人公告复核最新价格与股本状态。', size=19, after=50))
    body.append(p('· 若 %s 开盘即跌破前高 P，形态作废；名单不构成任何仓位或收益承诺。' % short,
                  size=19, after=50))
    return body


def _write_word_zip(sel, body, ctx, names, wps, v2, figdir, is_multi):
    """校验并封装 OOXML Word (.docx) 压缩包，返回文件元信息与 watchlist 6 元组。"""
    doc = ('<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
           '<w:document xmlns:w="%s" xmlns:r="%s" xmlns:wp="%s" xmlns:a="%s" xmlns:pic="%s">'
           '<w:body>%s<w:sectPr><w:pgSz w:w="11906" w:h="16838"/>'
           '<w:pgMar w:top="1134" w:right="1134" w:bottom="1134" w:left="1134"/></w:sectPr>'
           '</w:body></w:document>') % (W, R, WP, A, PIC, ''.join(body))
    bad_toks = [t for t in ('%%', '%s', 'nan', 'NaN') if t in doc]
    if bad_toks:
        raise RuntimeError('Word XML 包含非法占位符或缺失值: %s' % bad_toks)

    ct = ('<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
          '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
          '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
          '<Default Extension="xml" ContentType="application/xml"/>'
          '<Default Extension="png" ContentType="image/png"/>'
          '<Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>'
          '<Override PartName="/word/styles.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.styles+xml"/>'
          '</Types>')
    rels = ('<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            '<Relationship Id="rId1" Type="%s/officeDocument" Target="word/document.xml"/>'
            '</Relationships>') % R
    drels = ['<?xml version="1.0" encoding="UTF-8" standalone="yes"?>',
             '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">',
             '<Relationship Id="rId1" Type="%s/styles" Target="styles.xml"/>' % R]
    for i in range(1, len(sel) + 1):
        drels.append('<Relationship Id="rId%d" Type="%s/image" Target="media/w%d.png"/>' % (10 + i, R, i))
    drels.append('</Relationships>')
    styles = ('<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
              '<w:styles xmlns:w="%s"><w:docDefaults><w:rPrDefault><w:rPr>'
              '<w:rFonts w:ascii="Arial" w:hAnsi="Arial" w:eastAsia="Microsoft YaHei"/>'
              '<w:sz w:val="21"/></w:rPr></w:rPrDefault></w:docDefaults></w:styles>') % W

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, 'w', zipfile.ZIP_DEFLATED) as z:
        z.writestr('[Content_Types].xml', ct)
        z.writestr('_rels/.rels', rels)
        z.writestr('word/document.xml', doc)
        z.writestr('word/_rels/document.xml.rels', ''.join(drels))
        z.writestr('word/styles.xml', styles)
        for i in range(1, len(sel) + 1):
            z.write(os.path.join(figdir, 'w%d.png' % i), 'word/media/w%d.png' % i)

    out_path = ctx['docx_path']
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    try:
        with open(out_path, 'wb') as f:
            f.write(buf.getvalue())
    except OSError:
        out_path = out_path.replace('.docx', '_new.docx')
        with open(out_path, 'wb') as f:
            f.write(buf.getvalue())

    with zipfile.ZipFile(out_path) as z:
        bad = z.testzip()
        names_in = z.namelist()
        md.parseString(z.read('word/document.xml'))
        md.parseString(z.read('word/_rels/document.xml.rels'))
    info = dict(path=out_path, bytes=os.path.getsize(out_path),
                entries=len(names_in),
                images=len([n for n in names_in if n.endswith('.png')]),
                zip_ok=bad is None,
                watchlist=[(x['sym'], x.get('name') or name_of(x['sym'], names), x['pat_name'],
                            round(x['w'] * 100, 2), '就绪' if x['ready'] else '观察', x['score'])
                           for x in sel] if is_multi else [
                    (x['sym'], name_of(x['sym'], names), x['ncond'],
                     round(x['width'] * 100, 2), pre_shape(x, wps)['tag'],
                     v2_shape(x, v2)) for x in sel])
    return info


def main():
    """向后兼容：单独运行仍生成 2026-11-09 文档。"""
    wl = json.load(io.open(os.path.join(OUT, 'watchlist_1109.json'), encoding='utf-8'))
    sm = json.load(io.open(os.path.join(OUT, 'summary.json'), encoding='utf-8'))
    wp = os.path.join(OUT, 'watch_pre_struct.json')
    wps = json.load(io.open(wp, encoding='utf-8')) if os.path.exists(wp) else {}
    vp = os.path.join(OUT, 'watch_pre_v2.json')
    v2 = json.load(io.open(vp, encoding='utf-8')) if os.path.exists(vp) else {}
    sel = list(wl['list'])
    sel.sort(key=lambda x: (-x['ncond'], -x['ok'], x['width']))
    ctx = dict(as_of='2026-11-09', cut='2026-11-06',
               total=wl['total'], confirmed=wl['confirmed'],
               strict_n=sm['strict']['n'], universe=4917,
               docx_path=DOCX, figdir=FIGS,
               names=load_names(), wps=wps, v2=v2)
    info = build_docx(sel, ctx)
    print('docx:', info['path'], info['bytes'], 'bytes')
    print('entries:', info['entries'], 'images:', info['images'], 'zip_ok:', info['zip_ok'])
    print('watchlist:', len(sel), '只 ->', info['watchlist'])


if __name__ == '__main__':
    main()
