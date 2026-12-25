#!/usr/bin/env python3
"""平台突破后站稳跟随 v2 + 3%窄止损: 历史随机6例K线.
每例: 触发日前100个交易日(含触发日) + 买入后20日, 同图连续.
买点=触发次日开盘; 窄止损=买入价-3%(价格止损); pivot=结构失效位;
空间标尺=+10%/+20%; 时间止损=20日到期. T+1后才可退出(idx>=1),
同日双碰按止损先算. R口径: +20%止盈/-3%止损/20日收盘, 扣摩擦0.30%.
价格: 新浪未复权K线(当时成交价), pivot按触发日收盘比例换算.
随机种子固定, 6只不同股票, 不按结果挑.
"""
import json, os, urllib.request
import numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D

BASE = os.path.dirname(os.path.abspath(__file__))
for f in ['/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc']:
    if os.path.exists(f):
        font_manager.fontManager.addfont(f)
plt.rcParams['font.family'] = 'Noto Sans CJK JP'
plt.rcParams['axes.unicode_minus'] = False
HDR = {"Referer": "https://finance.sina.com.cn", "User-Agent": "Mozilla/5.0"}
SEED = 2026122502
STOP = 0.03
FEE = 0.003
N_CASES = 6

def get(url):
    req = urllib.request.Request(url, headers=HDR)
    with urllib.request.urlopen(req, timeout=30) as r:
        return r.read().decode('utf-8', 'ignore')

def fetch(sym):
    kl = json.loads(get("https://money.finance.sina.com.cn/quotes_service/api/json_v2.php/"
                        f"CN_MarketData.getKLineData?symbol={sym}&scale=240&ma=no&datalen=10000"))
    df = pd.DataFrame(kl)
    df['date'] = pd.to_datetime(df['day'])
    for c in ['open', 'high', 'low', 'close', 'volume']:
        df[c] = df[c].astype(float)
    df = df.sort_values('date').drop_duplicates('date').reset_index(drop=True)
    return df[(df.close > 0) & (df.volume > 0)].reset_index(drop=True)

q = pd.read_csv(os.path.join(BASE, 'platform_forming_5pct_candidate_trades.csv'),
                parse_dates=['date', 'entry_date', 't0_date'])
pool = q[(q.closes_below_before == 0) & (~q.already_conf.astype(bool)) &
         (q.entry_width.between(0.02, 0.09)) & (~q.entry_limitup.astype(bool)) &
         (q.d >= 100) & q.mfe20.notna() & q.fwd20.notna()].copy()
print('pool', len(pool), 'seed', SEED)
rng = np.random.default_rng(SEED)
order = rng.permutation(len(pool))

names = {}
try:
    rows = json.load(open(os.path.join(BASE, 'data/_list.json')))
    names = {r['symbol']: r['name'] for r in rows}
except Exception:
    pass

picked, seen, skipped = [], set(), []
for i in order:
    if len(picked) >= N_CASES:
        break
    r = pool.iloc[i]
    if r.sym in seen:
        continue
    try:
        df = fetch(r.sym)
        hit = df.index[df.date == r.date]
        ehit = df.index[df.date == r.entry_date]
        assert len(hit) and len(ehit), 'date not found'
        d, e = int(hit[0]), int(ehit[0])
        assert e == d + 1 and d >= 99 and e + 19 < len(df), 'bars incomplete'
    except Exception as ex:
        skipped.append((r.sym, str(r.date)[:10], str(ex)))
        continue
    picked.append((r, df, d, e)); seen.add(r.sym)
print('picked', [(r.sym, str(r.date)[:10]) for r, _, _, _ in picked], 'skipped', skipped)
assert len(picked) == N_CASES

def candles(ax, sub, x0=0):
    for i, (_, row) in enumerate(sub.iterrows()):
        x = x0 + i
        col = '#c0392b' if row.close >= row.open else '#27ae60'
        ax.plot([x, x], [row.low, row.high], color=col, lw=0.9, zorder=3)
        ax.plot([x, x], [row.open, row.close], color=col, lw=3.2, zorder=3)

fig, axes = plt.subplots(N_CASES, 1, figsize=(19, 21))
summary = []
for row_i, (r, df, d, e) in enumerate(picked):
    ax = axes[row_i]
    scale = float(df.loc[d, 'close']) / float(r.close)
    pivot = float(r.pivot) * scale
    entry = float(df.loc[e, 'open'])
    narrow = entry * (1 - STOP)
    t10, t20 = entry * 1.10, entry * 1.20
    name = names.get(r.sym, '')
    grade = 'A级' if r.breadth60 > 0.6 else ('B级' if r.breadth60 >= 0.5 else 'C级')

    pre = df.iloc[d-99:d+1].reset_index(drop=True)      # x 0..99, 99=trigger
    fwd = df.iloc[e:e+20].reset_index(drop=True)        # x 100..119
    full = pd.concat([pre, fwd], ignore_index=True)

    # forward outcome (sellable from fwd idx1, same-day stop first)
    highs = fwd.high.values / entry - 1
    lows = fwd.low.values / entry - 1
    closes = fwd.close.values / entry - 1
    ev_day, ev_kind = 19, 'expiry'
    for j in range(1, 20):
        if lows[j] <= -STOP:
            ev_day, ev_kind = j, 'stop'; break
        if highs[j] >= 0.20:
            ev_day, ev_kind = j, 'target20'; break
    if ev_kind == 'stop':
        exit_ret, exit_price = -STOP, narrow
    elif ev_kind == 'target20':
        exit_ret, exit_price = 0.20, t20
    else:
        exit_ret, exit_price = float(closes[19]), float(fwd.loc[19, 'close'])
    r_net = (exit_ret - FEE) / STOP
    # first +10 before stop?
    first10 = next((j for j in range(1, 20) if highs[j] >= 0.10), None)
    first_stop = next((j for j in range(1, 20) if lows[j] <= -STOP), None)
    if first10 is not None and (first_stop is None or first10 < first_stop):
        space_txt = f'先摸+10%(第{first10+1}日)'
    elif first_stop is not None and (first10 is None or first_stop <= first10):
        space_txt = f'先触-3%止损(第{first_stop+1}日)'
    else:
        space_txt = '20日内+10%/-3%都没碰'
    mfe_j = int(np.argmax(highs)); mfe = float(highs[mfe_j])
    mae = float(lows.min())
    washed = bool(ev_kind == 'stop' and ev_day < 19 and highs[ev_day+1:].max() >= 0.10)
    washed20 = bool(ev_kind == 'stop' and ev_day < 19 and highs[ev_day+1:].max() >= 0.20)
    outcome = {'stop': f'窄止损出局 第{ev_day+1}日', 'target20': f'摸+20%止盈 第{ev_day+1}日',
               'expiry': '20日到期(时间止损)'}[ev_kind]
    if washed20:
        outcome += '，止损后又摸+20%(洗掉赢家)'
    elif washed:
        outcome += '，止损后又摸+10%(被洗)'

    summary.append(dict(case=row_i+1, sym=r.sym, name=name, t0=str(r.t0_date)[:10],
                        trigger=str(r.date)[:10], entry_date=str(r.entry_date)[:10],
                        grade=grade, breadth60=float(r.breadth60), width=float(r.width),
                        age=int(r.age), box60=float(r.box60), ret60=float(r.ret60_pre),
                        entry=entry, narrow_stop=narrow, pivot=pivot,
                        pivot_dist=entry/pivot-1, plus10=t10, plus20=t20,
                        first_event=space_txt, outcome=outcome, exit_day=ev_day+1,
                        exit_price=exit_price, ret_net=exit_ret-FEE, R_net=r_net,
                        mfe20=mfe, mfe_day=mfe_j+1, mae20=mae,
                        fwd20_close=float(closes[19]), washed10=washed, washed20=washed20))

    # --- draw ---
    ax.axvspan(99.5, 119.5, color='#f9e79f', alpha=0.35, zorder=0)
    ax.text(109.5, 0.97, '买入后20日', ha='center', va='top', fontsize=10,
            color='#7d6608', transform=ax.get_xaxis_transform())
    ax.text(49.5, 0.97, '过去100日（含触发日）', ha='center', va='top', fontsize=10,
            color='#555555', transform=ax.get_xaxis_transform())
    candles(ax, full)
    # volume
    ax2 = ax.twinx()
    cols = ['#c0392b' if c >= o else '#27ae60' for o, c in zip(full.open, full.close)]
    ax2.bar(range(len(full)), full.volume, color=cols, alpha=0.15, width=0.8, zorder=0)
    ax2.set_ylim(0, full.volume.max()*5); ax2.set_yticks([])
    # structure pivot across whole chart
    ax.axhline(pivot, color='blue', ls='--', lw=1.3, zorder=2)
    ax.text(1, pivot, f' pivot结构失效 {pivot:.2f}（距买点{entry/pivot-1:.1%}）',
            color='blue', fontsize=10, va='bottom',
            bbox=dict(facecolor='white', alpha=0.75, edgecolor='none', pad=1))
    # t0 breakout
    t0hit = df.index[df.date == r.t0_date]
    if len(t0hit):
        t0x = int(t0hit[0]) - (d - 99)
        if 0 <= t0x < 100:
            ax.axvline(t0x, color='orange', lw=1.3, zorder=2)
            ax.annotate(f"t0突破 {str(r.t0_date)[:10]}", xy=(t0x, float(df.loc[int(t0hit[0]), 'close'])),
                        xytext=(max(t0x-26, 2), 0.80), textcoords=('data', 'axes fraction'),
                        fontsize=10, color='#b9770e',
                        arrowprops=dict(arrowstyle='->', color='orange'))
    # trigger + buy
    ax.axvline(99, color='purple', lw=1.2, ls=':', zorder=2)
    ax.scatter([100], [entry], marker='^', color='purple', s=170, zorder=7,
               edgecolors='white', linewidths=0.8)
    ax.annotate(f"★买点 {str(r.entry_date)[:10]} 开盘{entry:.2f}\n触发{str(r.date)[:10]} 宽{r.width:.1%} age{int(r.age)}",
                xy=(100, entry), xytext=(62, 0.88), textcoords=('data', 'axes fraction'),
                fontsize=10.5, color='purple', fontweight='bold',
                bbox=dict(facecolor='white', alpha=0.85, edgecolor='purple', pad=2),
                arrowprops=dict(arrowstyle='->', color='purple'))
    # forward-only level segments
    for y, col, ls, lab in [
            (narrow, '#d35400', '-', f'窄止损-3% {narrow:.2f}'),
            (entry, 'purple', ':', f'买入价 {entry:.2f}'),
            (t10, '#148f77', '--', f'+10%空间 {t10:.2f}'),
            (t20, '#148f77', '-', f'+20%空间 {t20:.2f}')]:
        ax.plot([99.5, 119.5], [y, y], color=col, ls=ls, lw=1.6 if col != 'purple' else 1.2, zorder=4)
        ax.text(119.7, y, lab, color=col, fontsize=9.5, va='center', fontweight='bold')
    # max space star
    ax.scatter([100+mfe_j], [float(fwd.loc[mfe_j, 'high'])], marker='*', color='#b7950b',
               s=320, zorder=7, edgecolors='white', linewidths=0.7)
    ax.annotate(f'最大空间 {mfe:+.1%}（第{mfe_j+1}日）',
                xy=(100+mfe_j, float(fwd.loc[mfe_j, 'high'])),
                xytext=(101, 0.06), textcoords=('data', 'axes fraction'),
                fontsize=10, color='#7d6608', fontweight='bold',
                bbox=dict(facecolor='white', alpha=0.85, edgecolor='#b7950b', pad=2),
                arrowprops=dict(arrowstyle='->', color='#b7950b'))
    # exit marker
    ax.scatter([100+ev_day], [exit_price], marker='x', color='black', s=170,
               linewidths=2.8, zorder=8)
    ax.set_xlim(-2, 132); ax.grid(alpha=0.2); ax.tick_params(labelsize=9)
    ticks = [0, 25, 50, 75, 99, 109, 119]
    ax.set_xticks(ticks)
    ax.set_xticklabels([str(full.loc[t, 'date'])[:10] for t in ticks], fontsize=9)
    ax.set_title(f"案例{row_i+1} {name} {r.sym[-6:]}｜环境{grade}(breadth{r.breadth60:.2f}) "
                 f"box60={r.box60:.0%} ret60={r.ret60_pre:.0%}｜{space_txt}｜{outcome}｜"
                 f"R={r_net:+.2f}(扣摩擦) 20日收{closes[19]:+.1%} 最深{mae:.1%}",
                 fontsize=12.5, loc='left',
                 color='#c0392b' if r_net > 0 else '#1e8449', fontweight='bold')
    if row_i == 0:
        ax.legend(handles=[
            Line2D([0], [0], marker='^', color='w', markerfacecolor='purple', markersize=11, label='买点(触发次日开盘)'),
            Line2D([0], [0], color='#d35400', lw=2, label='窄止损-3%(价格止损)'),
            Line2D([0], [0], color='blue', ls='--', label='pivot(结构失效)'),
            Line2D([0], [0], color='#148f77', ls='--', label='+10%/+20%空间标尺'),
            Line2D([0], [0], marker='*', color='w', markerfacecolor='#b7950b', markersize=14, label='20日最大空间'),
            Line2D([0], [0], marker='x', color='black', ls='', markersize=10, label='退出(+20%/-3%/20日到期)'),
        ], fontsize=9, loc='upper left', framealpha=0.9, ncol=3)

fig.suptitle(f'平台突破后站稳跟随 v2 + 窄止损3%｜历史随机{N_CASES}例（种子{SEED}，池{len(pool)}笔，不同股票，不挑结果）\n'
             '每例左=过去100日，右黄底=买入后20日｜红涨绿跌｜T+1后退出，同日双碰止损先算｜价格为止损最后一道防线，pivot结构/20日时间为提前撤退参照',
             fontsize=15, fontweight='bold')
fig.tight_layout(rect=[0, 0, 1, 0.965])
out = os.path.join(BASE, 'platform_narrow_cases.png')
fig.savefig(out, dpi=150)
print(out)
sdf = pd.DataFrame(summary)
sdf.to_csv(os.path.join(BASE, 'platform_narrow_cases.csv'), index=False)
print(sdf.to_string(index=False))
