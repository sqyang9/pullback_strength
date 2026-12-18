# -*- coding: utf-8 -*-
"""
d51 — 按修复后的基础数据检验唯一母题：
    突破前高 → 缩量收缩回踩 → 3–5% 窄止损 → 后面有没有「一定涨幅」

不产出账户净值、不做订单队列、不做板块分层、不做实盘执行验收。
只回答「作为主观交易的定量信号，这个形态后面是否比无条件 / 追高更容易出现一波涨幅」。
"""
import os, json, sys
from pathlib import Path
import numpy as np
import pandas as pd

OUT = r'E:\00_programing\A股数据\research\pullback_strength\00_fix'
if len(sys.argv) > 1:
    OUT = sys.argv[1]
else:
    OUT = os.path.join(OUT, (Path(OUT)/'history_current.txt').read_text(encoding='utf-8').strip())
RAW = r'E:\00_programing\A股数据\kdata\parquet\day\none'
HFQ = r'E:\00_programing\A股数据\research\pullback_strength\01_data\stock_hfq'

df = pd.read_parquet(os.path.join(OUT, 'signals_fixed.parquet'))
bd = pd.read_parquet(os.path.join(OUT, 'baseline_random.parquet'))
ad = pd.read_parquet(os.path.join(OUT, 'corporate_actions.parquet'))
wd = pd.read_parquet(os.path.join(OUT, 'watch_1109.parquet')) \
    if os.path.exists(os.path.join(OUT, 'watch_1109.parquet')) else pd.DataFrame()

S = df[df.strict].copy()          # 主口径：T1 收盘确实低于突破收盘（真回踩）
A = df[df.first_loose].copy()                     # 宽松口径：并列报告
B = bd.copy()

TH20 = [0.05, 0.08, 0.10, 0.15, 0.20]
TH60 = [0.10, 0.20, 0.30, 0.50]


def desc(x, name):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return dict(name=name, n=int(len(x)), mean=round(float(x.mean()), 4),
                median=round(float(np.median(x)), 4),
                p25=round(float(np.percentile(x, 25)), 4),
                p75=round(float(np.percentile(x, 75)), 4),
                p90=round(float(np.percentile(x, 90)), 4))


def hits(x, ths):
    x = np.asarray(x, float)
    return {('>=%.0f%%' % (t * 100)): round(float(np.mean(x[np.isfinite(x)] >= t)), 4) for t in ths}


def block(d, label):
    return dict(label=label, n=int(len(d)),
                mfe20=desc(d.mfe20, 'mfe20'), mfe60=desc(d.mfe60, 'mfe60'),
                ret20=desc(d.ret20, 'ret20'), ret60=desc(d.ret60, 'ret60'),
                hit20=hits(d.mfe20, TH20), hit60=hits(d.mfe60, TH60),
                win20=round(float(np.nanmean(d.ret20 > 0)), 4),
                win60=round(float((d.ret60.dropna() > 0).mean()), 4),
                r_stop_mean=round(float(np.nanmean(d.r_stop)), 4),
                r_trail_mean=round(float(np.nanmean(d.r_trail)), 4),
                chase=dict(mfe20=desc(d.chase_mfe20, 'chase_mfe20'),
                           mfe60=desc(d.chase_mfe60, 'chase_mfe60'),
                           ret20=desc(d.chase_ret20, 'chase_ret20'),
                           hit20=hits(d.chase_mfe20, TH20),
                           hit60=hits(d.chase_mfe60, TH60)))


res = dict(
    universe=dict(stocks=len(pd.read_parquet(os.path.join(OUT, 'universe.parquet'))), actions=int(len(ad)), signals_all=int(len(A)),
                  signals_strict=int(len(S)), baseline_rows=int(len(B))),
    strict=block(S, '主口径 · 收盘真回踩'),
    loose=block(A, '宽松口径 · 仅盘中回踩'),
    baseline=dict(n=int(len(B)), mfe20=desc(B.mfe20, 'mfe20'), mfe60=desc(B.mfe60, 'mfe60'),
                  ret20=desc(B.ret20, 'ret20'), ret60=desc(B.ret60, 'ret60'),
                  hit20=hits(B.mfe20, TH20), hit60=hits(B.mfe60, TH60),
                  win20=round(float(np.nanmean(B.ret20 > 0)), 4),
                  win60=round(float(np.nanmean(B.ret60 > 0)), 4)),
    periods={},
)

for lo, hi, label in [('2009-01-01', '2017-01-01', '2009–2016'),
                      ('2017-01-01', '2027-01-01', '2017–2026')]:
    d = S[(S.d0 >= lo) & (S.d0 < hi)]
    res['periods'][label] = block(d, label)

# 增量：主口径 vs 随机基准
inc = {}
for k in res['strict']['hit20']:
    inc['hit20 ' + k] = round(res['strict']['hit20'][k] - res['baseline']['hit20'][k], 4)
for k in res['strict']['hit60']:
    inc['hit60 ' + k] = round(res['strict']['hit60'][k] - res['baseline']['hit60'][k], 4)
inc['win20'] = round(res['strict']['win20'] - res['baseline']['win20'], 4)
inc['win60'] = round(res['strict']['win60'] - res['baseline']['win60'], 4)
inc['mfe20_mean'] = round(res['strict']['mfe20']['mean'] - res['baseline']['mfe20']['mean'], 4)
inc['mfe60_mean'] = round(res['strict']['mfe60']['mean'] - res['baseline']['mfe60']['mean'], 4)
inc['ret20_mean'] = round(res['strict']['ret20']['mean'] - res['baseline']['ret20']['mean'], 4)
res['increment_vs_random'] = inc

# 追高对照：回踩买 - T0 追高买
chase = {}
for k in res['strict']['hit20']:
    chase['hit20 ' + k] = round(res['strict']['hit20'][k] - res['strict']['chase']['hit20'][k], 4)
for k in res['strict']['hit60']:
    chase['hit60 ' + k] = round(res['strict']['hit60'][k] - res['strict']['chase']['hit60'][k], 4)
chase['mfe20_mean'] = round(res['strict']['mfe20']['mean'] - res['strict']['chase']['mfe20']['mean'], 4)
chase['mfe60_mean'] = round(res['strict']['mfe60']['mean'] - res['strict']['chase']['mfe60']['mean'], 4)
res['increment_vs_chase'] = chase

# 修复验收：只有窗口内无公司行动时，raw 原价与 adj 才在同一尺度，两者宽度应完全相等；
# 有公司行动时 adj 已把前高换算到 T1 尺度，raw 直接比较必然失真（正是审计指出的问题）
act_by_sym = ad.groupby('sym')['d'].apply(set).to_dict()
sample = S.sample(min(60, len(S)), random_state=1108)
clean, corp = [], []
for _, r in sample.iterrows():
    fp = os.path.join(RAW, r.mkt, r.sym + '.parquet')
    if not os.path.exists(fp):
        continue
    a = pd.read_parquet(fp, columns=['datetime', 'high', 'close'])
    a['d'] = pd.to_datetime(a['datetime']).dt.strftime('%Y-%m-%d')
    a = a.set_index('d')
    if r.d1 not in a.index or r.d0 not in a.index:
        continue
    i1, i0 = a.index.get_loc(r.d1), a.index.get_loc(r.d0)
    win_dates = set(a.index[max(0, i0 - 60):i1 + 1])
    has_act = bool(win_dates & act_by_sym.get(r.sym, set()))
    rawE = float(a.close.iloc[i1])
    rawP = float(a.high.iloc[max(0, i0 - 60):i0].max())
    if rawP <= 0:
        continue
    w_raw = (rawE - rawP) / rawE
    rec = dict(sym=r.sym, d1=r.d1, width_adj=round(float(r.width), 6),
               width_raw=round(w_raw, 6), diff=round(float(r.width) - w_raw, 6))
    (corp if has_act else clean).append(rec)
res['price_scale_audit'] = dict(
    sampled=len(clean) + len(corp), clean_n=len(clean),
    max_abs_diff_clean=round(max((abs(c['diff']) for c in clean), default=0), 8),
    clean_exact_3to5=sum(1 for c in clean if 0.03 <= c['width_raw'] < 0.05),
    corp_n=len(corp), corp_example=corp[0] if corp else None,
    samples=clean[:6])

# 11/9 候选：按满足条件数排序
watch = []
if len(wd):
    for _, r in wd.iterrows():
        cond = json.loads(r['cond'])
        nok = sum(1 for v in cond.values() if v)
        watch.append(dict(
            sym=r.sym, mkt=r.mkt, d0=r.d0, d1=r.d1,
            pivot=float(r.pivot), entry=float(r.entry), close_t0=float(r.close_t0),
            width=float(r.width), days_wait=int(r.days_wait),
            ok=bool(r.ok), ncond=nok, cond=cond,
            vol_ratio=float(r.vol_ratio), tr_ratio=float(r.tr_ratio),
            atr5_ratio=float(r.atr5_ratio), box60=float(r.box60),
            bars=json.loads(r['bars'])))
    watch.sort(key=lambda x: (-x['ncond'], -x['ok'], x['width']))
res['watch_1109'] = dict(total=len(watch), confirmed=sum(1 for w in watch if w['ok']),
                         list=watch[:12])
with open(os.path.join(OUT, 'watchlist_1109.json'), 'w', encoding='utf-8') as f:
    json.dump(res['watch_1109'], f, ensure_ascii=False)

# 典型案例（供下次新案例用，本次只在结论里列 3 个）
top = S.sort_values('mfe60', ascending=False).head(8)
res['example_cases'] = top[['sym', 'mkt', 'd0', 'd1', 'pivot', 'entry', 'width',
                            'mfe20', 'mfe60', 'ret20', 'ret60', 'r_trail']].to_dict('records')
res['strict']['target_before_stop20'] = [float(S.target_first.mean()), float((S.target_first | S.ambiguous).mean())]
with open(os.path.join(OUT, 'summary.json'), 'w', encoding='utf-8') as f:
    json.dump(res, f, ensure_ascii=False, indent=2)

# Report only computed statistics for this generation.
st = res['strict']
bounds = st['target_before_stop20']
lines = ['# 突破回踩历史重放', '',
         f"冻结样本截止 2026-11-06。宽松首日 {len(A):,} 笔，严格首日 {len(S):,} 笔；随机基准 {len(B):,} 个时点。",
         '', '| 统计 | 严格信号 | 随机时点 |', '|---|---:|---:|']
for days, level in [(20, '>=5%'), (20, '>=10%'), (60, '>=20%')]:
    key = f'hit{days}'
    lines.append(f"| {days} 日路径 {level} | {st[key][level]:.2%} | {res['baseline'][key][level]:.2%} |")
lines += ['', f"20 日内先触及 +10% 的比例为 {bounds[0]:.2%}–{bounds[1]:.2%}。区间反映同根日线的先后顺序不明。",
          f"完整 60 根观察窗 {st['mfe60']['n']} 笔，固定止损 {st['r_stop_mean']:+.4f}R，移动止盈 {st['r_trail_mean']:+.4f}R。",
          '按确认日收盘作为参考价，跳空跌破按开盘价模拟退出。盘前实际可成交价、费用及交易限制会改变结果。', '']
for period, stats in res['periods'].items():
    lines.append(f"- {period}，{stats['n']} 笔，移动止盈 {stats['r_trail_mean']:+.4f}R。")
(Path(OUT)/'RESULT.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')
