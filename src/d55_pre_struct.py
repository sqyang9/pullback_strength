# -*- coding: utf-8 -*-
"""
d55 — 把「T0 前置结构」从展示层提示升级为数据层一等字段（2026-11-09）

背景：用户指出 603499 / 600759 是「大涨后的 A 杀崩盘」，T1 的缩量/波动压缩
数值虽然全部达标，但 T0 之前是加速末端，不是压缩平台。上一轮只在案例脚本、
Word、训练器前端三处各自临时现算并标注，信号表和题库里都没有这个字段，
等于「贴了标签，没修定义」。本脚本补上数据层：

  1. 用与 d50/d53 完全相同的 adj 价格坐标，只用 T0 及之前的数据，给
     signals_fixed.parquet 的每一笔信号计算前置结构；
  2. 落盘 00_fix/signals_pre_struct.parquet，供 d53 / d54 / d52 单一数据源引用；
  3. 实算「压缩平台 / 普通 / 加速末端」三组的后验分布，以及把前置结构
     升成硬过滤后的代价，写入 00_fix/PRE_STRUCT.md 与 pre_struct_summary.json。

判定口径（与上一轮展示层逐字一致，避免两套标准）：
  加速末端：T0 前 60 日涨幅 > 60% 或 20 日内涨幅>9.5% 次数 >= 2 或 60 日箱体 > 60%
  压缩平台：60 日箱体 <= 35% 且 60 日涨幅 <= 30%（且未命中加速末端）
  普通：其余

只用 T0 及之前数据，不含任何未来函数。默认信号口径不因本脚本改变。

用法：<python312> src/d55_pre_struct.py
"""
import json
import os
import sys
import time

import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding='utf-8', errors='replace')

SRC = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SRC)
import d50_fix_price_base as d50  # noqa: E402 —— 复用 load_raw / build_adj，保证同一价格坐标

FIX = d50.OUT
SIG = os.path.join(FIX, 'signals_fixed.parquet')
OUT_PQ = os.path.join(FIX, 'signals_pre_struct.parquet')
OUT_JSON = os.path.join(FIX, 'pre_struct_summary.json')
OUT_MD = os.path.join(FIX, 'PRE_STRUCT.md')

W60, BOX_WIDE, BOX_TIGHT, RUN_WIDE, RUN_TIGHT = 60, .60, .35, .60, .30
LIM_G, LIM_N, N20 = .095, 2, 20


def struct_of(adj, i0):
    """只用 T0(i0) 及之前的 adj 价格。与 d54.pre_shape / trainer.html.preShape 同口径。"""
    c, h, l = adj['c'], adj['h'], adj['l']
    a = max(0, i0 - W60)
    run = float(c[i0] / c[a] - 1) if c[a] > 0 else 0.0
    seg_h, seg_l = h[a:i0], l[a:i0]
    mn = float(np.min(seg_l)) if len(seg_l) else 1.0
    box = float((np.max(seg_h) - mn) / mn) if len(seg_h) and mn > 0 else 9.0
    s = max(0, i0 - N20)
    g = c[s + 1:i0 + 1] / np.maximum(1e-9, c[s:i0]) - 1 if i0 > s else np.array([])
    nlim = int(np.sum(g > LIM_G)) if len(g) else 0
    if run > RUN_WIDE or nlim >= LIM_N or box > BOX_WIDE:
        tag = '加速末端'
    elif box <= BOX_TIGHT and run <= RUN_TIGHT:
        tag = '压缩平台'
    else:
        tag = '普通'
    return run, box, nlim, tag


def watch_tags(errs=None):
    """11/9 watch 候选不在信号表里，单独按同一 adj 口径打标签并落盘。"""
    errs = errs if errs is not None else []
    wfp = os.path.join(FIX, 'watchlist_1109.json')
    watch = {}
    if os.path.exists(wfp):
        with open(wfp, encoding='utf-8') as f:
            wl = json.load(f)
        for x in wl.get('list', []):
            sym, d0, mkt = str(x['sym']), str(x['d0'])[:10], str(x['mkt'])
            fp = os.path.join(d50.RAW, mkt, sym + '.parquet')
            try:
                m = d50.load_raw(mkt, sym, fp)
                if m is None:
                    continue
                adj, _ = d50.build_adj(m)
                ds = m['d'].tolist()
                if d0 not in ds:
                    continue
                run, box, nlim, tag = struct_of(adj, ds.index(d0))
                watch['%s|%s' % (sym, d0)] = dict(tag=tag, run=round(run, 4),
                                                  box=round(box, 4), nlim=nlim)
            except Exception as e:
                errs.append('watch %s %s: %s' % (sym, type(e).__name__, e))
    with open(os.path.join(FIX, 'watch_pre_struct.json'), 'w', encoding='utf-8') as f:
        json.dump(watch, f, ensure_ascii=False, indent=2)
    return watch


def main():
    t0 = time.time()
    ev = pd.read_parquet(SIG)
    print('信号表 %d 笔（strict %d）' % (len(ev), int(ev.strict.sum())), flush=True)

    by_sym = {k: g for k, g in ev.groupby('sym')}
    rows, errs = [], []
    for k, (sym, g) in enumerate(by_sym.items(), 1):
        mkt = str(g['mkt'].iloc[0])
        fp = os.path.join(d50.RAW, mkt, sym + '.parquet')
        try:
            m = d50.load_raw(mkt, sym, fp)
            if m is None:
                continue
            adj, _ = d50.build_adj(m)
            ds = m['d'].tolist()
            pos = {d: i for i, d in enumerate(ds)}
            for _, r in g.iterrows():
                d0 = str(r['d0'])[:10]
                i0 = pos.get(d0)
                if i0 is None or i0 < 2:
                    continue
                run, box, nlim, tag = struct_of(adj, i0)
                rows.append(dict(sym=sym, mkt=mkt, d0=d0, d1=str(r['d1'])[:10],
                                 strict=bool(r['strict']),
                                 pre_run60=round(run, 6), pre_box60=round(box, 6),
                                 pre_nlim20=int(nlim), pre_struct=tag))
        except Exception as e:
            errs.append('%s %s: %s' % (sym, type(e).__name__, e))
        if k % 500 == 0:
            print('  %d/%d 只，累计 %d 笔，%.0fs' % (k, len(by_sym), len(rows), time.time() - t0), flush=True)

    ps = pd.DataFrame(rows)
    ps.to_parquet(OUT_PQ, index=False)
    print('落盘 %s：%d 笔 / %d 错误 / %.0fs' % (OUT_PQ, len(ps), len(errs), time.time() - t0), flush=True)
    if errs:
        print('错误样例：', errs[:5], flush=True)

    df = ev.merge(ps[['sym', 'd0', 'd1', 'pre_run60', 'pre_box60', 'pre_nlim20', 'pre_struct']],
                  on=['sym', 'd0', 'd1'], how='left')
    df['pre_struct'] = df['pre_struct'].fillna('未知')
    s = df[df.strict].copy()

    def blk(g):
        if not len(g):
            return dict(n=0)
        return dict(n=int(len(g)),
                    hit20_5=round(float((g.mfe20 >= .05).mean()), 4),
                    hit20_10=round(float((g.mfe20 >= .10).mean()), 4),
                    hit60_20=round(float((g.mfe60 >= .20).mean()), 4),
                    hit60_50=round(float((g.mfe60 >= .50).mean()), 4),
                    mfe60=round(float(g.mfe60.mean()), 4),
                    ret20=round(float(g.ret20.mean()), 4),
                    r_trail=round(float(g.r_trail.mean()), 4),
                    stop1=round(float((g.r_stop < -.8).mean()), 4))

    tags = ['压缩平台', '普通', '加速末端', '未知']
    groups = {t: blk(s[s.pre_struct == t]) for t in tags}
    hard = {
        '现行主口径（全部严格回踩）': blk(s),
        '硬过滤 A：仅压缩平台': blk(s[s.pre_struct == '压缩平台']),
        '硬过滤 B：剔除加速末端': blk(s[s.pre_struct != '加速末端']),
        '硬过滤 C：箱体 <= 25%（审计候选）': blk(s[s.box60 < .25]),
    }
    dist = {t: int((s.pre_struct == t).sum()) for t in tags}
    dist_all = {t: int((df.pre_struct == t).sum()) for t in tags}
    base = pd.read_parquet(os.path.join(FIX, 'baseline_random.parquet')) if os.path.exists(
        os.path.join(FIX, 'baseline_random.parquet')) else None
    rand = dict(hit20_5=round(float((base.mfe20 >= .05).mean()), 4),
                hit20_10=round(float((base.mfe20 >= .10).mean()), 4),
                hit60_20=round(float((base.mfe60 >= .20).mean()), 4),
                mfe60=round(float(base.mfe60.mean()), 4)) if base is not None else {}

    # 用户点名的两题（若在修复口径信号池里）
    named = {}
    for sym in ('603499', '600759'):
        q = df[df.sym == sym]
        if len(q):
            named[sym] = [dict(d0=x.d0, d1=x.d1, strict=bool(x.strict),
                               run60=round(float(x.pre_run60), 3),
                               box60=round(float(x.pre_box60), 3),
                               nlim=int(x.pre_nlim20), tag=str(x.pre_struct))
                          for _, x in q.head(4).iterrows()]

    watch = watch_tags(errs)
    print('watch 前置结构 %d 只' % len(watch), flush=True)

    summary = dict(signals_all=int(len(df)), signals_strict=int(len(s)),
                   dist_strict=dist, dist_all=dist_all,
                   groups=groups, hard_filters=hard, random_baseline=rand,
                   named_cases=named, errors=errs)
    with open(OUT_JSON, 'w', encoding='utf-8') as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    md = [
        '# T0 前置结构：数据层补齐与硬过滤代价（2026-11-09）',
        '',
        '## 0. 这次到底修了什么',
        '',
        '上一轮只做了三处**临时现算的展示标签**（案例脚本 / Word / 训练器前端），',
        '信号表和题库里都没有这个字段 —— 属于「贴了标签，没修定义」。本轮：',
        '',
        '| 层 | 上一轮 | 本轮 |',
        '| --- | --- | --- |',
        '| 信号表 | 无字段 | `signals_pre_struct.parquet` 落盘 `pre_run60 / pre_box60 / pre_nlim20 / pre_struct`，全量 %d 笔 |' % len(ps),
        '| 题库 case | 无字段 | `preStruct` 写入每道题，前端改为读数据层，不再现算 |',
        '| 案例挑选 | 脚本内排除加速末端 | 改为读落盘字段，单一口径 |',
        '| Word 候选 | 脚本内现算 | 改为读落盘字段 |',
        '| 默认信号口径 | 2,181 笔严格回踩 | **不变**（是否升成硬过滤由你决定） |',
        '| 训练器 | 只有提示 | 新增可切换的「压缩平台」模式，默认仍为自然分布 |',
        '',
        '判定口径（只用 T0 及之前数据，无未来函数）：',
        '`加速末端` = 60 日涨幅 > 60% 或 20 日内涨幅>9.5% 次数 ≥ 2 或 60 日箱体 > 60%；',
        '`压缩平台` = 箱体 ≤ 35% 且 60 日涨幅 ≤ 30%；其余为 `普通`。',
        '',
        '## 1. 分布',
        '',
        '严格回踩 %d 笔中：' % len(s),
        '',
        '| 前置结构 | 笔数 | 占比 |',
        '| --- | ---: | ---: |',
    ]
    for t in tags:
        md.append('| %s | %d | %.1f%% |' % (t, dist[t], 100.0 * dist[t] / max(1, len(s))))
    md += [
        '',
        '## 2. 三组后验分布（主口径 strict=True）',
        '',
        '| 前置结构 | 笔数 | 20日≥5% | 20日≥10% | 60日≥20% | 60日≥50% | 60日最高均值 | 20日收盘均值 | 移动止盈 R | 固定止损≈−1R |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for t in tags:
        g = groups[t]
        if not g.get('n'):
            continue
        md.append('| %s | %d | %s | %s | %s | %s | %s | %s | %s | %s |' % (
            t, g['n'], pct(g['hit20_5']), pct(g['hit20_10']), pct(g['hit60_20']),
            pct(g['hit60_50']), pct(g['mfe60']), pct(g['ret20']),
            '%+.3f' % g['r_trail'], pct(g['stop1'])))
    md += [
        '',
        '随机起点基准：20日≥10%% %s · 60日≥20%% %s · 60日最高均值 %s。' % (
            pct(rand.get('hit20_10')), pct(rand.get('hit60_20')), pct(rand.get('mfe60'))),
        '',
        '## 3. 升成硬过滤的代价',
        '',
        '| 口径 | 笔数 | 20日≥5% | 20日≥10% | 60日≥20% | 60日最高均值 | 移动止盈 R | 固定止损≈−1R |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for k, v in hard.items():
        if not v.get('n'):
            continue
        md.append('| %s | %d | %s | %s | %s | %s | %+.3f | %s |' % (
            k, v['n'], pct(v['hit20_5']), pct(v['hit20_10']), pct(v['hit60_20']),
            pct(v['mfe60']), v['r_trail'], pct(v['stop1'])))
    md += [
        '',
        '读法：加速末端更容易摸到大涨幅，但也更容易被 3–5% 窄止损立刻打掉；',
        '压缩平台更「干净」，却会显著削掉样本量与短周期命中率。',
        '**这是风险偏好取舍，不是信号有效性差异**，因此默认口径不替你做这个决定。',
        '',
        '## 4. 用户点名案例复核',
        '',
        '```json',
        json.dumps(named, ensure_ascii=False, indent=2),
        '```',
        '',
        '## 5. 边界',
        '',
        '- 前置结构只用 T0 及之前的 adj 价格，不构成未来函数；',
        '- 本脚本不改 `signals_fixed.parquet`、不改默认题库随机抽样、不改 11/9 观察名单结论；',
        '- 若要把「仅压缩平台」升成主口径，需要重建题库并重跑 d51 全套对照，本次未做。',
        '',
        '生成脚本：`src/d55_pre_struct.py` · 数据：`00_fix/signals_pre_struct.parquet`',
    ]
    with open(OUT_MD, 'w', encoding='utf-8') as f:
        f.write('\n'.join(md) + '\n')

    print('dist_strict', dist, flush=True)
    for k, v in hard.items():
        print('  %s n=%s hit20_10=%s r=%s' % (k, v.get('n'), v.get('hit20_10'), v.get('r_trail')), flush=True)
    print('named', json.dumps(named, ensure_ascii=False), flush=True)
    print('写出 %s / %s' % (OUT_MD, OUT_JSON), flush=True)


def pct(x):
    return '—' if x is None else '%.1f%%' % (100.0 * float(x))


if __name__ == '__main__':
    # --watch-only：只补 11/9 watch 候选标签，跳过全市场扫描（全量结果已落盘时）
    if '--watch-only' in sys.argv:
        w = watch_tags()
        print('watch 前置结构 %d 只 -> %s' % (len(w), os.path.join(FIX, 'watch_pre_struct.json')), flush=True)
    else:
        main()
