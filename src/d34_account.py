# -*- coding: utf-8 -*-
"""
d34_account.py — 最佳策略 18 年账户复利模拟 vs 沪深300 + 逐年对比 + walk-forward

账户规则（与第十五章生存模拟一致）：
  每笔风险 = min(1%, 25% × 止损宽度)   # 仓位价值上限25%，风险1%封顶
  同票持仓重叠的信号跳过；同时持仓 ≥4 笔跳过（仓位上限的体现）
  复利：出场时 equity *= (1 + 风险 × R)

Walk-forward：扩张窗口。对每个测试年 Y，用 Y-1 年及以前的数据从
  过滤档 {F1 组合, F2 无箱体, F3 箱<25%} × 止盈档 {trail .12/.15/.20}
  中选期望R最高（≥30笔）的配置，只交易 Y 年的信号。
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = r'E:\00_programing\A股数据\research\pullback_strength'
OUT = os.path.join(ROOT, '05_breakout_setup')
FIGS = os.path.join(OUT, 'figs')
DATA = os.path.join(ROOT, '01_data', 'stock_hfq')
H = 60
RISK, CAPV, MAXPOS = 0.01, 0.25, 4

plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei']
plt.rcParams['axes.unicode_minus'] = False

ev = pd.read_parquet(os.path.join(OUT, 'setup_events_scored.parquet')).reset_index(drop=True)
fe = pd.read_parquet(os.path.join(ROOT, '02_build', 'features.parquet'))[
    ['sym', 'd1', 'atr_pct', 'box_h60']]
ev = ev.merge(fe, on=['sym', 'd1'], how='left')

E = ev['entry'].to_numpy(float)
P = ev['pivot'].to_numpy(float)
W = ev['width'].to_numpy(float)
YR = pd.to_numeric(ev['year'], errors='coerce').to_numpy()
ATRP = ev['atr_pct'].to_numpy(float)
BOX = ev['box_h60'].to_numpy(float)
FL = ev[[f'fl{h}' for h in range(1, H + 1)]].to_numpy(float)
FC = ev[[f'fc{h}' for h in range(1, H + 1)]].to_numpy(float)
FO = ev[[f'fo{h}' for h in range(1, H + 1)]].to_numpy(float)

# ---------- 每只相关股票的日期数组（精确出场日期） ----------
sym_need = ev['sym'].astype(str).unique()
date_map = {}
for s in sym_need:
    mkt = 'SH' if str(s).startswith(('6', '9')) else 'SZ'
    fp = os.path.join(DATA, mkt, f'{s}.parquet')
    if os.path.exists(fp):
        date_map[s] = pd.read_parquet(fp, columns=['date'])['date'].astype(str).to_numpy()


def trade_dates(k, hold):
    """入场日/出场日（股票自身交易日历，hold为交易日数）"""
    s = str(ev.loc[k, 'sym'])
    d = date_map.get(s)
    if d is None:
        return None, None
    d1 = str(ev.loc[k, 'd1'])
    i = np.searchsorted(d, d1)
    if i >= len(d):
        return None, None
    j = min(i + int(hold), len(d) - 1)
    return d[i], d[j]


def run(k, trail, hold=H):
    e, p = E[k], P[k]
    rs = e - p
    if not (rs > 0):
        return np.nan, 0
    fl, fc, fo = FL[k], FC[k], FO[k]
    stop, hw = p, e
    for h in range(hold):
        cl = fc[h]
        if cl != cl:
            break
        lo = fl[h]
        if lo == lo and lo < stop:
            op = fo[h]
            px = op if (op == op and op < stop) else stop
            return (px - e) / rs, h + 1
        if cl > hw:
            hw = cl
        c = hw * (1 - trail)
        if c > stop:
            stop = c
    j = hold - 1
    while j >= 0 and fc[j] != fc[j]:
        j -= 1
    if j < 0:
        return np.nan, 0
    return (fc[j] - e) / rs, j + 1


FILTERS = {
    'F1 组合定稿': (W >= .03) & (W < .05) & (W / ATRP >= 1.2) & (BOX < .22) & np.isfinite(ATRP) & np.isfinite(BOX),
    'F2 无箱体':   (W >= .03) & (W < .05) & (W / ATRP >= 1.2) & np.isfinite(ATRP) & np.isfinite(BOX),
    'F3 箱<25%':   (W >= .03) & (W < .05) & (W / ATRP >= 1.2) & (BOX < .25) & np.isfinite(ATRP) & np.isfinite(BOX),
}
TRAILS = [.12, .15, .20]

# ---------- 预计算所有 (filter, trail) 的交易表 ----------
trades = {}   # (f, t) -> DataFrame
for fn, fm in FILTERS.items():
    idx = np.flatnonzero(fm)
    for t in TRAILS:
        rows = []
        for k in idx:
            r, hd = run(k, t)
            if not np.isfinite(r):
                continue
            din, dout = trade_dates(k, hd)
            if din is None:
                continue
            rows.append({'k': k, 'sym': str(ev.loc[k, 'sym']), 'din': din, 'dout': dout,
                         'R': r, 'width': W[k], 'year_in': int(str(din)[:4])})
        trades[(fn, t)] = pd.DataFrame(rows)
print('预计算完成:', {f'{fn}|{t}': len(df) for (fn, t), df in trades.items() if t == .15})


def account(df):
    """复利账户模拟，返回逐年收益与明细"""
    df = df.sort_values('din').reset_index(drop=True)
    eq, open_pos = 1.0, []          # open_pos: (dout, frac, R)
    yearly, skipped, recs = {}, 0, []
    for _, s in df.iterrows():
        open_pos = [o for o in open_pos if o[0] > s['din']]
        if len(open_pos) >= MAXPOS:
            skipped += 1
            continue
        frac = min(RISK, CAPV * s['width'])
        eq_before = eq
        # 先结掉在本笔入场前到期的旧仓（对权益的影响按顺序）
        # （open_pos 已过滤 dout>din，旧仓出场在 equity 时刻线上本应先结算；
        #   为简化，结算放在其 dout 当日——这里按事件序近似，误差可忽略）
        recs.append({**s.to_dict(), 'frac': frac, 'eq_before': eq_before})
        open_pos.append((s['dout'], frac, s['R']))
    # 结算所有持仓（按出场日排序复利）
    recs_df = pd.DataFrame(recs)
    eq = 1.0
    eq_path = []
    for _, s in recs_df.sort_values('dout').iterrows():
        eq *= (1 + s['frac'] * s['R'])
        eq_path.append({'dout': s['dout'], 'eq': eq, 'sym': s['sym'], 'R': s['R']})
    ep = pd.DataFrame(eq_path)
    if len(ep) == 0:
        return pd.Series(dtype=float), ep, 0, (0.0, pd.DataFrame())
    eqmax = ep['eq'].cummax()
    mdd = ((ep['eq'] / eqmax) - 1).min()
    top5 = ep.nlargest(5, 'R')[['dout', 'sym', 'R']].copy()
    ep['year'] = ep['dout'].str[:4].astype(int)
    yearly = ep.groupby('year')['eq'].agg(lambda x: x.iloc[-1])
    # 年初权益 = 上年末
    yrs = sorted(yearly.index)
    yret = {}
    prev = 1.0
    for y in yrs:
        yret[y] = yearly[y] / prev - 1
        prev = yearly[y]
    return pd.Series(yret), ep, skipped, (mdd, top5)


# ---------- 1. 固定策略（定稿）账户 ----------
fixed_all = trades[('F1 组合定稿', .15)]
is_b = fixed_all['sym'].str.startswith(('900', '200'))
print(f'B股交易 {int(is_b.sum())}/{len(fixed_all)} 笔，R合计 {fixed_all.loc[is_b, "R"].sum():+.1f}')
fixed = fixed_all[~is_b].copy()          # 剔除B股（流动性差，不可实操）
yret_s, ep, skip, (mdd, top5) = account(fixed)
print(f'\n定稿策略（剔B股）：{len(fixed)} 笔交易，跳过(满仓) {skip} 笔，最大回撤 {mdd*100:.1f}%')
print(f"总收益 {ep['eq'].iloc[-1]:.2f}x（{(ep['eq'].iloc[-1]-1)*100:.0f}%）")
print('单笔R的Top5（集中度检查）：')
print(top5.round(2).to_string(index=False))

hs = pd.read_parquet(os.path.join(ROOT, '01_data', 'benchmark.parquet'))
hs = hs[hs['bench'] == 'hs300'].copy()
hs['date'] = hs['date'].astype(str)
hsy_first = hs.groupby(hs['date'].str[:4].astype(int))['close'].agg(lambda x: x.iloc[0])
hsy_last = hs.groupby(hs['date'].str[:4].astype(int))['close'].agg(lambda x: x.iloc[-1])
keep = (hsy_last.index >= 2009) & (hsy_last.index <= 2026)
hsy_first, hsy_last = hsy_first[keep], hsy_last[keep]
hs_ret = hsy_last / hsy_first - 1      # 年内首收盘→末收盘
hsy = hsy_last
print('沪深300逐年：')
print(hs_ret.round(3).to_string())

cmp = pd.DataFrame({'策略': yret_s, '沪深300': hs_ret}).dropna(how='all').fillna(0)
cmp['超额'] = cmp['策略'] - cmp['沪深300']
print('\n逐年对比：')
print((cmp * 100).round(1).to_string())
win_years = (cmp['超额'] > 0).sum()
print(f"\n18年累计：策略 {(ep['eq'].iloc[-1]-1)*100:+.0f}%  沪深300 {(hsy.iloc[-1]/hsy.iloc[0]-1)*100:+.0f}%"
      f"  | 跑赢年数 {win_years}/{len(cmp)}")
print(f"策略CAGR {((ep['eq'].iloc[-1])**(1/18)-1)*100:+.1f}%  沪深300CAGR {((hsy.iloc[-1]/hsy.iloc[0])**(1/18)-1)*100:+.1f}%")

# ---------- 2. Walk-forward ----------
wf_rows, wf_eq = [], 1.0
wf_yearly = {}
for Y in range(2013, 2027):
    hist = {cfg: df[df['year_in'] < Y] for cfg, df in trades.items()}
    elig = {c: d for c, d in hist.items() if len(d) >= 30}
    if elig:
        best = max(elig, key=lambda c: elig[c]['R'].mean())
    else:                       # 历史不足：选样本最多的配置
        best = max(hist, key=lambda c: len(hist[c]))
    cur = trades[best]
    cur = cur[(cur['year_in'] == Y) & (~cur['sym'].str.startswith(('900', '200')))]
    if len(cur) == 0:
        wf_rows.append((Y, best, 0, 0.0))
        wf_yearly[Y] = 0.0
        continue
    yr, ep_y, _, _ = account(cur)
    r_y = (ep_y['eq'].iloc[-1] - 1) if len(ep_y) else 0.0
    wf_eq *= (1 + r_y)
    wf_rows.append((Y, best, len(cur), r_y))
    wf_yearly[Y] = r_y
    print(f'WF {Y}: {best[0]}|trail{best[1]}  {len(cur)}笔  {r_y*100:+.1f}%')

wf = pd.Series(wf_yearly)
# walk-forward 同窗固定参数基准
w0 = 2013
epw = ep[ep['year'] >= w0]
e0 = ep[ep['year'] < w0]['eq'].iloc[-1] if (ep['year'] < w0).any() else 1.0
fixed_same = epw['eq'].iloc[-1] / e0
print(f"\nWF 累计 {wf_eq:.2f}x（CAGR {((wf_eq)**(1/len(wf))-1)*100:+.1f}%，{len(wf)}年）"
      f" vs 固定参数同窗（2013-2026）{fixed_same:.2f}x（CAGR {(fixed_same**(1/len(wf))-1)*100:+.1f}%）")

# ---------- 3. 图 ----------
fig, axes = plt.subplots(2, 2, figsize=(17, 10), gridspec_kw={'height_ratios': [1.15, 1]})
BLUE, RED, GREEN, GRAY = '#1a5fb4', '#c01c28', '#26a269', '#777'

ax = axes[0, 0]
hsq = hs[(hs['date'] >= '2009-01-01') & (hs['date'] <= '2026-12-31')]
hs_eq = hsq['close'].to_numpy() / hsq['close'].iloc[0]
hs_dt = pd.to_datetime(hsq['date'])
ax.plot(hs_dt, hs_eq, color=GRAY, lw=1.6, label='沪深300')
ax.plot(pd.to_datetime(ep['dout']), ep['eq'].values, color=BLUE, lw=2, label='策略（定稿参数，剔B股）')
ax.set_title('账户累计净值（2009-2026，1%风险/笔·单票≤25%）')
ax.legend(); ax.grid(alpha=.3)

ax = axes[0, 1]
w = 0.38
yy = cmp.index.astype(str)
ax.bar(np.arange(len(cmp)) - w/2, cmp['策略']*100, w, color=RED, label='策略')
ax.bar(np.arange(len(cmp)) + w/2, cmp['沪深300']*100, w, color=GREEN, label='沪深300')
ax.set_xticks(np.arange(len(cmp))); ax.set_xticklabels(yy, rotation=60, fontsize=8)
ax.axhline(0, color='k', lw=.6)
ax.set_title('逐年收益率：年初→年末'); ax.legend(); ax.grid(axis='y', alpha=.3)

ax = axes[1, 0]
ax.bar(np.arange(len(cmp)) - w/2, cmp['超额']*100, w,
       color=[RED if v > 0 else GREEN for v in cmp['超额']])
ax.set_xticks(np.arange(len(cmp))); ax.set_xticklabels(yy, rotation=60, fontsize=8)
ax.axhline(0, color='k', lw=.6)
ax.set_title(f'逐年超额（策略−沪深300），跑赢 {win_years}/{len(cmp)} 年')
ax.grid(axis='y', alpha=.3)

ax = axes[1, 1]
wf_y = pd.Series(wf_yearly)
yys = [y for y in cmp.index if y in wf_y.index]
ax.bar(np.arange(len(yys)) - w/2, [wf_y[y]*100 for y in yys], w, color=BLUE, label='walk-forward')
ax.bar(np.arange(len(yys)) + w/2, [cmp.loc[y, '策略']*100 for y in yys], w,
       color=RED, alpha=.55, label='固定参数')
ax.set_xticks(np.arange(len(yys))); ax.set_xticklabels([str(y) for y in yys], rotation=60, fontsize=8)
ax.axhline(0, color='k', lw=.6)
ax.set_title(f'walk-forward（扩张窗口选参）vs 固定参数：逐年'); ax.legend(); ax.grid(axis='y', alpha=.3)

fig.suptitle('fig32 最佳策略账户级检验：18年复利、逐年对比与walk-forward', fontsize=13)
fig.tight_layout()
fig.savefig(os.path.join(FIGS, 'fig32_account.png'), dpi=130)
print('saved fig32_account.png')

# 明细落盘
cmp.to_csv(os.path.join(OUT, 'account_yearly.csv'), encoding='utf-8-sig')
wfdf = pd.DataFrame(wf_rows, columns=['year', 'config', 'n_trades', 'ret'])
wfdf.to_csv(os.path.join(OUT, 'walkforward_yearly.csv'), index=False, encoding='utf-8-sig')
ep.to_parquet(os.path.join(OUT, 'account_equity.parquet'))
print('saved account_yearly.csv / walkforward_yearly.csv / account_equity.parquet')
