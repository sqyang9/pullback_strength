#!/usr/bin/env python3
"""Random 3 historical cases under platform morphology v2.
Left: 100 trading days up to trigger close (blind). Right: reveal entry..+20d.
Prices refetched from Sina public API (unadjusted + qfq factors), scaled to
candidate CSV close at trigger if factor vintage differs.
"""
import json, os, re, urllib.request
import numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager

BASE = os.path.dirname(os.path.abspath(__file__))
for f in ['/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc']:
    if os.path.exists(f):
        font_manager.fontManager.addfont(f)
plt.rcParams['font.family'] = 'Noto Sans CJK JP'
plt.rcParams['axes.unicode_minus'] = False
HDR = {"Referer": "https://finance.sina.com.cn", "User-Agent": "Mozilla/5.0"}
SEED = 20261225

def get(url):
    req = urllib.request.Request(url, headers=HDR)
    with urllib.request.urlopen(req, timeout=30) as r:
        return r.read().decode('utf-8', 'ignore')

def fetch_qfq(sym):  # returns UNadjusted bars; levels rescaled below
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
# v2 exact: candidate file already age5-9/width4-6/box/ret60; enforce rest + executable guard
pool = q[(q.closes_below_before == 0) & (~q.already_conf.astype(bool)) &
         (q.entry_width.between(0.02, 0.09)) & (~q.entry_limitup.astype(bool)) &
         (q.d >= 100)].copy()
print('pool', len(pool), 'seed', SEED)
rng = np.random.default_rng(SEED)
# random order, take first 3 distinct symbols
order = rng.permutation(len(pool))
picked, seen = [], set()
for i in order:
    r = pool.iloc[i]
    if r.sym in seen:
        continue
    picked.append(r); seen.add(r.sym)
    if len(picked) == 3:
        break

names = {}
try:
    rows = json.load(open(os.path.join(BASE, 'data/_list.json')))
    names = {r['symbol']: r['name'] for r in rows}
except Exception:
    pass

def candles(ax, sub, x0=0):
    for i, (_, row) in enumerate(sub.iterrows()):
        x = x0 + i
        col = '#c0392b' if row.close >= row.open else '#27ae60'
        ax.plot([x, x], [row.low, row.high], color=col, lw=0.9)
        ax.plot([x, x], [row.open, row.close], color=col, lw=3.0)

fig, axes = plt.subplots(3, 2, figsize=(19, 13),
                         gridspec_kw={'width_ratios': [3.1, 1.15]})
summary = []
for row_i, r in enumerate(picked):
    df = fetch_qfq(r.sym)
    # locate trigger by date (index d in old vintage may shift if bars added/filtered)
    hit = df.index[df.date == r.date]
    assert len(hit), f"trigger date not found {r.sym} {r.date}"
    d = int(hit[0])
    scale = float(df.loc[d, 'close']) / float(r.close)  # qfq(csv) -> actual traded price then
    t0hit = df.index[df.date == r.t0_date]
    t0 = int(t0hit[0]) if len(t0hit) else d - int(r.age)
    name = names.get(r.sym, '')
    entry = float(r.entry)*scale; pivot = float(r.pivot)*scale
    exit_price = entry + float(r.r_b20) * (entry - pivot)
    exit_idx = d + 1 + int(r.hold_b20)
    reason = {'stop': 'pivot盘中止损', 'trail': '15%移动止盈', 'expiry': '20日到期'}.get(r.exit_b20, r.exit_b20)
    grade = 'A级' if r.breadth60 > 0.6 else ('B级' if r.breadth60 >= 0.5 else 'C级')
    summary.append(dict(sym=r.sym, name=name, t0=str(r.t0_date)[:10], trigger=str(r.date)[:10],
                        entry_date=str(r.entry_date)[:10], pivot=pivot, trigger_close=float(df.loc[d,'close']),
                        width=float(r.width), age=int(r.age), box60=float(r.box60), ret60=float(r.ret60_pre),
                        vol_r=float(r.vol_r), breadth60=float(r.breadth60), grade=grade,
                        entry=entry, exit_price=exit_price, exit_reason=reason,
                        hold=int(r.hold_b20), r_net=float(r.r_b20_net), scale=scale))
    # LEFT blind: past 100 trading days ending trigger day
    ax = axes[row_i, 0]
    sub = df.iloc[d-99:d+1].reset_index(drop=True)
    candles(ax, sub)
    ax.axhline(pivot, color='blue', ls='--', lw=1.3)
    ax.text(1, pivot, f' pivot/失效位 {pivot:.2f}（60日高，收盘跌破作废）',
            color='blue', fontsize=10, va='bottom')
    t0x = t0 - (d - 99)
    if 0 <= t0x < 100:
        ax.axvline(t0x, color='orange', lw=1.4)
        ax.annotate(f"t0突破 {str(r.t0_date)[:10]}\n收盘{float(r.close_t0)*scale:.2f}",
                    xy=(t0x, float(r.close_t0)*scale), xytext=(0.52, 0.86), textcoords='axes fraction',
                    fontsize=10, color='#b9770e',
                    arrowprops=dict(arrowstyle='->', color='orange'))
    ax.axvline(99, color='purple', lw=1.6)
    ax.annotate(f"触发日 {str(r.date)[:10]} 收盘{float(df.loc[d,'close']):.2f}\n宽{r.width:.1%} age{int(r.age)} 从未收破pivot\n★次日开盘买（右图揭晓）",
                xy=(99, float(df.loc[d,'close'])), xytext=(0.70, 0.68), textcoords='axes fraction',
                fontsize=10.5, color='purple', fontweight='bold',
                arrowprops=dict(arrowstyle='->', color='purple'))
    # volume mini bars at bottom via twin
    ax2 = ax.twinx()
    cols = ['#c0392b' if c >= o else '#27ae60' for o, c in zip(sub.open, sub.close)]
    ax2.bar(range(len(sub)), sub.volume, color=cols, alpha=0.18, width=0.8)
    ax2.set_ylim(0, sub.volume.max()*4.5); ax2.set_yticks([])
    ax.set_xlim(-2, 103); ax.grid(alpha=0.2)
    ticks = [0, 25, 50, 75, 99]
    ax.set_xticks(ticks)
    ax.set_xticklabels([str(sub.loc[t, 'date'])[:10] for t in ticks], fontsize=9)
    ax.set_title(f"案例{row_i+1} {name} {r.sym[-6:]}｜过去100日（至触发日，未看未来）"
                 f" box60={r.box60:.0%} ret60={r.ret60_pre:.0%} 量比{r.vol_r:.2f} 环境{grade}(breadth{r.breadth60:.2f})",
                 fontsize=12, loc='left')
    # RIGHT reveal: entry day .. entry+20 (21 bars max)
    ax = axes[row_i, 1]
    hi = min(len(df), d + 22)
    sub2 = df.iloc[d+1:hi].reset_index(drop=True)
    candles(ax, sub2)
    ax.axhline(pivot, color='blue', ls='--', lw=1.3, label='pivot止损')
    ax.axhline(entry, color='purple', ls=':', lw=1.3, label='买入价')
    ax.scatter([0], [entry], marker='^', color='purple', s=110, zorder=6)
    ex = int(r.hold_b20)
    ax.scatter([ex], [exit_price], marker='x', color='black', s=130, linewidths=2.4, zorder=6)
    ax.annotate(f"买 {str(r.entry_date)[:10]} 开盘{entry:.2f}",
                xy=(0, entry), xytext=(1, entry*1.045), fontsize=10, color='purple',
                arrowprops=dict(arrowstyle='->', color='purple'))
    ax.annotate(f"出 {reason}\n{exit_price:.2f} 持{int(r.hold_b20)}日\nR={r.r_b20_net:+.2f}（扣摩擦）",
                xy=(ex, exit_price), xytext=(0.38, 0.18), textcoords='axes fraction',
                fontsize=10.5, fontweight='bold',
                color='#c0392b' if r.r_b20_net > 0 else '#27ae60',
                arrowprops=dict(arrowstyle='->', color='black'))
    ax.set_xlim(-2, 22); ax.grid(alpha=0.2); ax.legend(fontsize=9, loc='best')
    ax.set_title('揭晓：买入后20日', fontsize=12, loc='left')
    ax.tick_params(labelsize=9)

fig.suptitle(f'平台突破后站稳跟随 v2｜历史随机3例（种子{SEED}，池{len(pool)}笔）｜左=过去100日盲看，右=后续揭晓｜红涨绿跌',
             fontsize=15, fontweight='bold')
fig.tight_layout(rect=[0, 0, 1, 0.97])
out = os.path.join(BASE, 'platform_random3.png')
fig.savefig(out, dpi=150)
print(out)
print(pd.DataFrame(summary).to_string(index=False))
pd.DataFrame(summary).to_csv(os.path.join(BASE, 'platform_random3.csv'), index=False)
