#!/usr/bin/env python3
"""强势市积极做突破 + 环境分档仓位研究（口径二账户层 + 信号层）。

事前声明（全部报告，不挑最好看的）：
市场状态（事前判定）：信号日/买入日前一交易日全市场等权指数状态（combo定义）：
  强势 = 距250日高>-10% 且站上MA60 且站上MA60股票占比>50%
  熊末 = 距250日高<-20%；其余震荡。
  注：中证全指缓存2012-06起、dd250约2013-06后才有，故主口径用等权指数全历史；
  另报中证全指强势定义与等权强势的一致性作稳健性。
强势市增量信号（只在强势日新增，其余环境不加）：
  P1 平台箱体放宽 box60<=0.65（均衡0.50），余同均衡档，增量笔
  P2 平台TR放宽   tr5_pre<=0.85（均衡0.70），余同均衡档，增量笔
  V1 VCP宽松增量  loose_fixed中非strict笔，固定7.5%止损
  B1 纯突破+量比  首收破60日高 且量>=1.5x前20日均量；止损=min(枢轴,入场*0.97)，
                  止损宽>10%跳过；同股20日去重
  信号层同时报同一放宽定义在非强势日的R（对照：是强势在帮忙还是放宽本身）。
环境分档仓位（只改新买入的风险/上限，存量不强平，无强制切换成本）：
  温和：强势 风险1.5%/cap8，震荡1.25%/cap5，熊末1%/cap5
  积极：强势 风险2%/cap10，震荡1.25%/cap5，熊末1%/cap5（用户想法：牛市仓位~90%）
  滞后敏感性：积极档但状态再滞后5个交易日才切换。
账户变体：基准 / 温和分档 / 积极分档 / 积极分档滞后5日 /
  基准+P1/P2/V1/B1（各一）/ 基准+全部增量(强势) / 基准+全部增量(全环境对照) /
  全部增量(强势)+积极分档。
基准=30万、风险1%、cap5、往返摩擦0.30%，应复现strategy_sim年化+10.2%/回撤-23.0%。
增益判定：全期与2017后双段同向才算数。多重比较在累积，数字是样本内上限。
"""
import os, json
import numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import systematic as S

BASE = S.BASE
INIT = 300_000.0
plt.rcParams['font.sans-serif'] = ['Noto Sans CJK JP', 'WenQuanYi Micro Hei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
rng = np.random.default_rng(42)

# ---------------- 市场状态（前一交易日） ----------------
mkt = S.load_market()  # state列为当日状态
mkt['state_prior'] = mkt['state'].shift(1)
state_prior = dict(zip(mkt['date'], mkt['state_prior']))
state_same = dict(zip(mkt['date'], mkt['state']))
# 中证全指强势定义（稳健性）
csi = pd.read_csv(os.path.join(BASE, 'index_sh000985.csv'), parse_dates=['date']).sort_values('date')
csi['hi250'] = csi['high'].shift(1).rolling(250).max()
csi['dd250'] = csi['close'] / csi['hi250'] - 1
csi_m = csi.merge(mkt[['date', 'breadth60', 'state']], on='date', how='inner').dropna(subset=['dd250'])
csi_m['csi_strong'] = (csi_m.dd250 > -0.10) & (csi_m.breadth60 > 0.5)
csi_m['ew_strong'] = csi_m.state == '强势'
agree = float((csi_m.csi_strong == csi_m.ew_strong).mean()) if len(csi_m) else np.nan

def prior_state(d):
    # 信号日为交易日时取其前一交易日状态；非交易日取<=d最近日的前日状态近似
    if d in state_prior:
        return state_prior[d]
    i = np.searchsorted(mkt['date'].values.astype('datetime64[ns]'),
                        np.datetime64(d), side='right') - 1
    return mkt['state'].iloc[i] if i >= 0 else '未知'

# ---------------- 信号层退出重演（executable口径） ----------------
def replay(sym, buy_idx, expiry_idx, entry, stop, form):
    df = S.load_stock(sym)
    if df is None or buy_idx >= len(df):
        return None
    if S.oneword_limit(df, buy_idx, sym, +1) or entry <= stop:
        return dict(skip='一字涨停/开盘破止损')
    maxc = S.maxc_init(form, entry, float(df.close[buy_idx]))
    pending = False; exit_i = exit_p = None
    for i in range(buy_idx + 1, len(df)):
        if pending:
            if S.oneword_limit(df, i, sym, -1):
                continue
            exit_i, exit_p = i, float(df.open[i]); break
        if i > expiry_idx:
            break
        protect = max(stop, 0.85 * maxc)
        if df.low[i] <= protect:
            if S.oneword_limit(df, i, sym, -1):
                pending = True; continue
            exit_i = i
            exit_p = float(df.open[i]) if df.open[i] < protect else float(protect)
            break
        if i == expiry_idx:
            if S.oneword_limit(df, i, sym, -1):
                pending = True; continue
            exit_i, exit_p = i, float(df.close[i]); break
        maxc = max(maxc, float(df.close[i]))
    if exit_i is None:
        exit_i, exit_p = len(df) - 1, float(df.close[len(df) - 1])
    r_gross = (exit_p - entry) / (entry - stop)
    fee_r = 0.003 * entry / (entry - stop)  # 中性往返0.30%按入场本金，executable口径
    return dict(skip='', exit_date=df.date[exit_i], exit_price=exit_p,
                r_gross=r_gross, r_net=r_gross - fee_r)

def dedup_platform(sub):
    sub = sub.sort_values(['sym', 't1'])
    keep, last = [], {}
    for i, r in enumerate(sub.itertuples()):
        if r.t0 <= last.get(r.sym, -10**9) + 20:
            continue
        keep.append(i); last[r.sym] = r.t1
    return sub.iloc[keep].sort_values('t1').drop_duplicates(['sym', 't0'])

# ---------------- 平台放宽增量（expand_pool候选池） ----------------
pool = pd.read_csv(os.path.join(BASE, 'expand_pool.csv'), parse_dates=['date'])
pool = pool[pool.win == 60].copy()
bal_m = ((pool.box60 <= .5) & (pool.ret60_pre <= .3) & (pool.nlim20 < 2) &
         (pool.width >= .03) & (pool.width < .06) & (pool.vol3 <= .95) &
         (pool.tr5_pre <= .70) & (pool.atr5_20 <= .85))
bal = dedup_platform(pool[bal_m])
bal_keys = set(zip(bal.sym, bal.t0, bal.t1))
print(f'平台均衡复现 {len(bal)} 笔（基线257，池截断至{pool.date.max().date()}）')

def platform_addon(mask, label):
    sel = dedup_platform(pool[mask])
    sel = sel[[k not in bal_keys for k in zip(sel.sym, sel.t0, sel.t1)]]
    rows = []
    for r in sel.itertuples():
        df = S.load_stock(r.sym)
        if df is None:
            continue
        pos = df.attrs['pos']
        if r.date not in pos:
            continue
        t1 = pos[r.date]; t0 = int(r.t0)
        if t0 >= len(df) or t1 + 1 >= len(df):
            continue
        P = float(df.high[t0-60:t0].max()) if t0 >= 60 else np.nan
        entry = float(df.open[t1 + 1]); stop = P
        if not np.isfinite(stop) or entry <= stop:
            continue
        rows.append(dict(variant=label, sym=r.sym, form='平台', signal_date=r.date,
                         buy_date=df.date[t1 + 1], buy_idx=t1 + 1,
                         expiry_idx=min(t1 + 60, len(df) - 1),
                         entry=entry, stop=stop, width=(entry - stop) / entry,
                         box60=r.box60, tr5_pre=r.tr5_pre))
    return pd.DataFrame(rows)

p1 = platform_addon(bal_m | ((pool.box60 <= .65) & (pool.ret60_pre <= .3) &
                    (pool.nlim20 < 2) & (pool.width >= .03) & (pool.width < .06) &
                    (pool.vol3 <= .95) & (pool.tr5_pre <= .70) & (pool.atr5_20 <= .85)), 'P1平台箱体放宽')
p2 = platform_addon(bal_m | ((pool.box60 <= .5) & (pool.ret60_pre <= .3) &
                    (pool.nlim20 < 2) & (pool.width >= .03) & (pool.width < .06) &
                    (pool.vol3 <= .95) & (pool.tr5_pre <= .85) & (pool.atr5_20 <= .85)), 'P2平台TR放宽')
print('P1增量', len(p1), 'P2增量', len(p2))

# ---------------- VCP宽松增量 ----------------
vt = pd.read_csv(os.path.join(BASE, 'vcp_trades.csv'), parse_dates=['date'])
strict_keys = set(zip(vt[vt.group == 'strict_fixed'].sym, vt[vt.group == 'strict_fixed'].date))
loose = vt[vt.group == 'loose_fixed'].copy()
loose = loose[[k not in strict_keys for k in zip(loose.sym, loose.date)]]
rows = []
for r in loose.itertuples():
    df = S.load_stock(r.sym)
    if df is None:
        continue
    pos = df.attrs['pos']
    if r.date not in pos:
        continue
    t = pos[r.date]
    if t + 1 >= len(df):
        continue
    rows.append(dict(variant='V1 VCP宽松增量', sym=r.sym, form='VCP', signal_date=r.date,
                     buy_date=df.date[t + 1], buy_idx=t + 1,
                     expiry_idx=min(t + 1 + 60, len(df) - 1),
                     entry=float(df.open[t + 1]), stop=float(df.open[t + 1]) * 0.925,
                     width=0.075))
v1 = pd.DataFrame(rows)
print('V1增量', len(v1))

# ---------------- 纯突破+量比（全市场扫描） ----------------
syms = sorted(f[:-4] for f in os.listdir(os.path.join(BASE, 'data')) if f.endswith('.pkl'))
rows = []
for sym in syms:
    df = S.load_stock(sym)
    if df is None or len(df) < 200:
        continue
    o, h, l, c, v = (df[k].values for k in ['open', 'high', 'low', 'close', 'volume'])
    dates = df['date'].values; n = len(df)
    P = pd.Series(h).shift(1).rolling(60).max().values
    vol20 = pd.Series(v).shift(1).rolling(20).mean().values
    ma60 = pd.Series(c).rolling(60).mean().values
    last = -10**9
    anchor = np.zeros(n, bool)
    anchor[1:] = (c[1:] > P[1:]) & (c[:-1] <= P[:-1]) & (v[1:] >= 1.5 * vol20[1:])
    for t in np.where(anchor)[0]:
        if t < 85 or t >= n - 1 or dates[t] < np.datetime64('2009-01-01'):
            continue
        if t - last < 20:
            continue
        entry = float(o[t + 1])
        stop = min(float(P[t]), entry * 0.97)
        if entry <= stop or (entry - stop) / entry > 0.10:
            continue
        last = t
        rows.append(dict(variant='B1纯突破+量比', sym=sym, form='VCP',
                         signal_date=pd.Timestamp(dates[t]), buy_date=pd.Timestamp(dates[t + 1]),
                         buy_idx=t + 1, expiry_idx=min(t + 1 + 60, n - 1),
                         entry=entry, stop=stop, width=(entry - stop) / entry,
                         dist_ma60=float(c[t] / ma60[t] - 1) if ma60[t] > 0 else np.nan,
                         volr=float(v[t] / vol20[t])))
b1 = pd.DataFrame(rows)
print('B1纯突破', len(b1))

addons = pd.concat([p1, p2, v1, b1], ignore_index=True)
addons['state_prior'] = [prior_state(d) for d in addons.signal_date]
addons['strong'] = addons.state_prior == '强势'

# 信号层R重演
res = [replay(r.sym, int(r.buy_idx), int(r.expiry_idx), r.entry, r.stop, r.form)
       for r in addons.itertuples()]
addons['skip'] = [x['skip'] if x else '无数据' for x in res]
addons['r_net'] = [x.get('r_net', np.nan) if x else np.nan for x in res]
addons['exit_date'] = [x.get('exit_date', pd.NaT) if x else pd.NaT for x in res]
addons.to_csv(os.path.join(BASE, 'breakout_addon_signals.csv'), index=False)

def sig_stats(df):
    d = df[(df.skip == '') & df.r_net.notna()].copy()
    if not len(d):
        return dict(n=0)
    d = d.sort_values('exit_date')
    cur = mx = 0
    for x in d.r_net.values:
        cur = cur + 1 if x <= 0 else 0; mx = max(mx, cur)
    # 按月分块bootstrap CI
    d['ym'] = d.signal_date.dt.to_period('M').astype(str)
    groups = [g.r_net.values for _, g in d.groupby('ym')]
    if len(groups) >= 5:
        boots = []
        for _ in range(1000):
            idx = rng.integers(0, len(groups), len(groups))
            boots.append(np.concatenate([groups[i] for i in idx]).mean())
        lo, hi = np.percentile(boots, [2.5, 97.5])
    else:
        lo = hi = np.nan
    return dict(n=len(d), r=float(d.r_net.mean()), win=float((d.r_net > 0).mean()),
                streak=int(mx), ci_lo=float(lo), ci_hi=float(hi),
                r_pre17=float(d[d.signal_date < '2017-01-01'].r_net.mean())
                if (d.signal_date < '2017-01-01').any() else np.nan,
                n_pre17=int((d.signal_date < '2017-01-01').sum()),
                r_post17=float(d[d.signal_date >= '2017-01-01'].r_net.mean())
                if (d.signal_date >= '2017-01-01').any() else np.nan,
                n_post17=int((d.signal_date >= '2017-01-01').sum()))

sig_rows = []
for var, g in addons.groupby('variant'):
    for scope, gg in [('强势日', g[g.strong]), ('非强势日', g[~g.strong]), ('全环境', g)]:
        s = sig_stats(gg); s.update(variant=var, scope=scope,
                                    n_raw=len(gg), n_skip=int((gg.skip != '').sum()))
        sig_rows.append(s)
# 基准信号强势日对照（executable中性R）
ex = pd.read_csv(os.path.join(BASE, 'executable_signals.csv'), parse_dates=['signal_date'])
ex['state_prior'] = [prior_state(d) for d in ex.signal_date]
for form in ['平台', 'VCP']:
    g = ex[(ex.form == form) & (ex.state_prior == '强势') & ex['r_中性0.30%'].notna()]
    sig_rows.append(dict(variant=f'基准{form}(对照)', scope='强势日', n=len(g), n_raw=len(g),
                         n_skip=0, r=float(g['r_中性0.30%'].mean()),
                         win=float((g['r_中性0.30%'] > 0).mean()),
                         r_pre17=float(g[g.signal_date < '2017-01-01']['r_中性0.30%'].mean()),
                         n_pre17=int((g.signal_date < '2017-01-01').sum()),
                         r_post17=float(g[g.signal_date >= '2017-01-01']['r_中性0.30%'].mean()),
                         n_post17=int((g.signal_date >= '2017-01-01').sum())))
sig_df = pd.DataFrame(sig_rows)
sig_df.to_csv(os.path.join(BASE, 'breakout_signal_stats.csv'), index=False)
print(sig_df.to_string())

# ---------------- 账户层 ----------------
calendar = list(mkt['date'])
full_start = min(d for d in calendar if d >= S.START)
base_sig = S.load_signals(mkt)
base_sig['variant'] = '基准'

# 增量账户版：强势日 + 与基准同股信号间隔>30自然日（真增量）
base_by_sym = base_sig.groupby('sym')['signal_date'].apply(list).to_dict()
def incremental(df):
    keep = []
    for r in df.itertuples():
        ds = base_by_sym.get(r.sym, [])
        keep.append(all(abs((r.signal_date - d).days) > 30 for d in ds))
    return df[keep]

def to_account_sig(add):
    cols = ['sym', 'form', 'signal_date', 'buy_date', 'entry', 'stop', 'width',
            'buy_idx', 'expiry_idx', 'variant']
    a = add[cols].copy()
    a['state'] = [state_same.get(d, '未知') for d in a.signal_date]
    a['expiry_date'] = [S.load_stock(r.sym).date[int(r.expiry_idx)] for r in a.itertuples()]
    sig = pd.concat([base_sig, a], ignore_index=True)
    sig = sig.sort_values(['buy_date', 'signal_date', 'sym', 'form'], kind='mergesort').reset_index(drop=True)
    sig['signal_id'] = range(len(sig))
    return sig

strong_add = incremental(addons[addons.strong & (addons.skip == '')])
all_add = incremental(addons[addons.skip == ''])
print('账户增量 强势', strong_add.variant.value_counts().to_dict(),
      '全环境', all_add.variant.value_counts().to_dict())

def regime_schedule(mapping, lag=0):
    # mapping: state -> (risk, cap)；状态取买入日前一交易日（lag再滞后lag日）
    states = mkt['state'].shift(1 + lag)
    sched, prev = [], None
    for d, st in zip(mkt['date'], states):
        if d < full_start:
            continue
        risk, cap = mapping.get(st, mapping['震荡'])
        key = (risk, cap)
        if key != prev:
            sched.append((d, dict(cap=cap, risk=risk, rule='all')))
            prev = key
    return sched

FLAT = [(full_start, dict(cap=5, risk=0.01, rule='all'))]
MOD = regime_schedule({'强势': (0.015, 8), '震荡': (0.0125, 5), '熊末深跌': (0.01, 5)})
AGG = regime_schedule({'强势': (0.02, 10), '震荡': (0.0125, 5), '熊末深跌': (0.01, 5)})
AGG_LAG5 = regime_schedule({'强势': (0.02, 10), '震荡': (0.0125, 5), '熊末深跌': (0.01, 5)}, lag=5)

VARIANTS = [
    ('base', '基准 cap5/风险1%', base_sig, FLAT),
    ('regime_mod', '环境分档温和(强1.5%/cap8)', base_sig, MOD),
    ('regime_agg', '环境分档积极(强2%/cap10)', base_sig, AGG),
    ('regime_agg_lag5', '积极分档+状态滞后5日', base_sig, AGG_LAG5),
]
for var in ['P1平台箱体放宽', 'P2平台TR放宽', 'V1 VCP宽松增量', 'B1纯突破+量比']:
    VARIANTS.append((var, f'基准+{var}(强势)', to_account_sig(strong_add[strong_add.variant == var]), FLAT))
VARIANTS += [
    ('all_strong', '基准+全部增量(强势)', to_account_sig(strong_add), FLAT),
    ('all_env', '基准+全部增量(全环境对照)', to_account_sig(all_add), FLAT),
    ('combo', '全部增量(强势)+积极分档', to_account_sig(strong_add), AGG),
]

acct_rows, dailies, ledgers = [], {}, {}
for key, label, sig, sched in VARIANTS:
    led, daily = S.run_account(sig, calendar, full_start, S.END, sched, initial=INIT)
    dailies[key], ledgers[key] = daily, led
    for seg, a, b in [('全期', '2009-01-01', '2026-12-17'),
                      ('2009-16', '2009-01-01', '2016-12-31'),
                      ('2017-26', '2017-01-01', '2026-12-17')]:
        m = S.segment_metrics(daily, led, a, b, initial=INIT)
        acct_rows.append(dict(key=key, label=label, seg=seg, **m))
    led.to_csv(os.path.join(BASE, f'breakout_ledger_{key}.csv'), index=False)
    print(label, '期末', round(daily.nav.iloc[-1]))
acct = pd.DataFrame(acct_rows)
acct.to_csv(os.path.join(BASE, 'breakout_account_stats.csv'), index=False)
print(acct[acct.seg == '全期'][['label', 'ann', 'maxdd', 'sharpe', 'n_closed', 'avg_exposure']].to_string())
print(acct[acct.seg == '2017-26'][['label', 'ann', 'maxdd', 'sharpe']].to_string())

# 分环境仓位（按前一交易日状态）
exp_rows = []
for key in ['base', 'regime_mod', 'regime_agg', 'combo']:
    d = dailies[key].copy()
    d['state_prior'] = [state_prior.get(x, '未知') for x in d.date]
    for st, g in d.groupby('state_prior'):
        exp_rows.append(dict(key=key, state=st, days=len(g),
                             avg_exposure=float(g.exposure.mean()),
                             p90_exposure=float(g.exposure.quantile(.9)),
                             pct_days_exp80=float((g.exposure > .8).mean()),
                             avg_pos=float(g.n_positions.mean())))
exp_df = pd.DataFrame(exp_rows)
exp_df.to_csv(os.path.join(BASE, 'breakout_exposure_by_regime.csv'), index=False)
print(exp_df.to_string())

# 状态切换频率
st = mkt[(mkt.date >= full_start) & (mkt.date <= S.END)]['state']
switches = int((st != st.shift()).sum() - 1)
state_days = st.value_counts().to_dict()
# 强势段长度
runs, cur, prev = [], 0, None
for x in st:
    if x == '强势':
        cur += 1
    elif cur:
        runs.append(cur); cur = 0
if cur:
    runs.append(cur)

stats = dict(csi_ew_strong_agree=agree, csi_days=int(len(csi_m)),
             state_days={k: int(v) for k, v in state_days.items()},
             switches=switches, strong_runs=len(runs),
             strong_run_median=float(np.median(runs)) if runs else None,
             strong_run_mean=float(np.mean(runs)) if runs else None)
json.dump(stats, open(os.path.join(BASE, 'breakout_stats.json'), 'w'), ensure_ascii=False, indent=1)
print(stats)

# ---------------- 图 ----------------
fig, axes = plt.subplots(2, 2, figsize=(13, 9))
ax = axes[0, 0]
for key, lab in [('base', '基准'), ('regime_agg', '积极分档'), ('all_strong', '全部增量(强势)'),
                 ('combo', '增量+积极分档')]:
    d = dailies[key]
    ax.plot(d.date, d.nav / 1e4, lw=1.2, label=lab)
ax.set_yscale('log'); ax.set_ylabel('净值(万元, log)'); ax.legend(fontsize=8)
ax.set_title('账户净值: 基准 vs 分档/增量'); ax.grid(alpha=.3)
ax = axes[0, 1]
sub = acct[acct.seg.isin(['2009-16', '2017-26'])]
labels = list(dict.fromkeys(sub.label))
x = np.arange(len(labels)); w = .38
for i, seg in enumerate(['2009-16', '2017-26']):
    vals = [sub[(sub.label == l) & (sub.seg == seg)].ann.iloc[0] * 100 for l in labels]
    ax.bar(x + (i - .5) * w, vals, w, label=seg)
ax.set_xticks(x); ax.set_xticklabels([l.replace('基准+', '+') for l in labels], rotation=40, ha='right', fontsize=7)
ax.set_ylabel('年化%'); ax.legend(); ax.set_title('分年代年化'); ax.grid(axis='y', alpha=.3)
ax = axes[1, 0]
ss = sig_df[sig_df.scope.isin(['强势日', '非强势日']) & ~sig_df.variant.str.startswith('基准')]
vars_ = list(dict.fromkeys(ss.variant)); x = np.arange(len(vars_)); w = .38
for i, scope in enumerate(['强势日', '非强势日']):
    vals = [ss[(ss.variant == v) & (ss.scope == scope)].r.iloc[0] for v in vars_]
    ns = [ss[(ss.variant == v) & (ss.scope == scope)].n.iloc[0] for v in vars_]
    bars = ax.bar(x + (i - .5) * w, vals, w, label=scope)
    for b, n in zip(bars, ns):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height(), f'n={int(n)}',
                ha='center', va='bottom', fontsize=7)
ax.axhline(0, color='k', lw=.8); ax.set_xticks(x); ax.set_xticklabels(vars_, fontsize=8)
ax.set_ylabel('信号层R/笔(净摩擦)'); ax.legend(); ax.set_title('增量信号R: 强势日 vs 非强势日'); ax.grid(axis='y', alpha=.3)
ax = axes[1, 1]
for key, lab in [('base', '基准'), ('regime_agg', '积极分档'), ('combo', '增量+积极分档')]:
    d = dailies[key].copy()
    d['state_prior'] = [state_prior.get(x, '未知') for x in d.date]
    vals = [d[d.state_prior == s].exposure.mean() * 100 for s in ['强势', '震荡', '熊末深跌']]
    ax.bar(np.arange(3) + (['base', 'regime_agg', 'combo'].index(key) - 1) * .25, vals, .25, label=lab)
ax.axhline(90, color='r', ls='--', lw=1, label='90%目标')
ax.set_xticks(range(3)); ax.set_xticklabels(['强势', '震荡', '熊末深跌'])
ax.set_ylabel('平均仓位%'); ax.legend(fontsize=8); ax.set_title('分环境平均仓位'); ax.grid(axis='y', alpha=.3)
fig.tight_layout()
fig.savefig(os.path.join(BASE, 'breakout_compare.png'), dpi=150)
print('done')
