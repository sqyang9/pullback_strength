#!/usr/bin/env python3
"""三形态策略整套模拟：30万账户版 + 止损5%下限对照 + 指数叠加 + 抽样交易。
复用 systematic.py 引擎（冻结定义信号 executable_signals.csv 1009笔），不重定义形态。
"""
import os, json, urllib.request
import numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.patches import Rectangle
import systematic as S

BASE = S.BASE
plt.rcParams['font.sans-serif'] = ['Noto Sans CJK JP', 'WenQuanYi Micro Hei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
INIT = 300_000.0

# ---------- 指数拉取（腾讯公开K线，分段） ----------
def fetch_index(code, fname):
    path = os.path.join(BASE, fname)
    if os.path.exists(path):
        df = pd.read_csv(path, parse_dates=['date'])
        if df.date.max() >= pd.Timestamp('2026-12-17') and len(df) > 3000:
            return df
    rows = {}
    for y0 in range(2008, 2027, 2):
        a, b = f'{y0}-01-01', f'{min(y0+1,2026)}-12-31'
        url = f'https://web.ifzq.gtimg.cn/appstock/app/kline/kline?param={code},day,{a},{b},2000'
        req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0',
                                                   'Referer': 'https://gu.qq.com/'})
        p = json.loads(urllib.request.urlopen(req, timeout=30).read().decode('utf-8', 'ignore'))
        for r in p['data'][code]['day']:
            rows[r[0]] = r
    df = pd.DataFrame([rows[k] for k in sorted(rows)],
                      columns=['date', 'open', 'close', 'high', 'low', 'volume'])
    df['date'] = pd.to_datetime(df['date'])
    for c in ['open', 'close', 'high', 'low', 'volume']:
        df[c] = df[c].astype(float)
    df.to_csv(path, index=False)
    return df

def metrics(daily, led, start, end, init=INIT):
    d = daily[(daily.date >= pd.Timestamp(start)) & (daily.date <= pd.Timestamp(end))].copy()
    nav0 = init if pd.Timestamp(start) <= daily.date.min() else \
        float(daily[daily.date < pd.Timestamp(start)].nav.iloc[-1])
    nav1 = float(d.nav.iloc[-1]); yrs = len(d) / 252
    ret = d.nav.pct_change().dropna()
    # 段首日收益相对段初净值
    r0 = d.nav.iloc[0] / nav0 - 1
    ret = pd.concat([pd.Series([r0]), ret.reset_index(drop=True)])
    dd = d.nav / d.nav.cummax() - 1
    # 段内回撤含段初点
    peak = max(nav0, d.nav.max()); ddmin = min(dd.min(), d.nav.min() / peak - 1) \
        if d.nav.idxmin() < d.nav.idxmax() else dd.min()
    filled = led[(led.status == '成交') & (led.buy_date >= pd.Timestamp(start)) &
                 (led.buy_date <= pd.Timestamp(end))]
    wins = (filled.pnl > 0)
    streak = cur = 0
    for w in wins:
        cur = 0 if w else cur + 1; streak = max(streak, cur)
    return dict(nav_end=nav1, total=nav1 / nav0 - 1, ann=(nav1 / nav0) ** (1 / yrs) - 1,
                maxdd=float(dd.min()), sharpe=float(ret.mean() / ret.std() * np.sqrt(252))
                if ret.std() > 0 else np.nan,
                n=len(filled), win=float(wins.mean()) if len(filled) else np.nan,
                streak=streak, exposure=float(d.exposure.mean()),
                avg_pos=float(d.n_positions.mean()),
                avg_r=float(filled.r_net.mean()) if len(filled) else np.nan)

def idx_ret(idx, a, b):
    s = idx[(idx.date >= pd.Timestamp(a)) & (idx.date <= pd.Timestamp(b))]
    if len(s) < 2: return np.nan
    pre = idx[idx.date < pd.Timestamp(a)]
    base = float(pre.close.iloc[-1]) if len(pre) else float(s.close.iloc[0])
    return float(s.close.iloc[-1]) / base - 1

def main():
    mkt = S.load_market(); calendar = list(mkt['date'])
    sig = S.load_signals(mkt)
    full_start = min(d for d in calendar if d >= S.START)
    print('signals', len(sig), 'start', full_start, 'end', S.END)

    led, daily = S.run_account(sig, calendar, full_start, S.END,
                               [(full_start, S.BENCH)], initial=INIT)
    # 止损5%下限档：宽度<5%的信号止损放宽到入场价-5%（仓位随之变小）
    sig5 = sig.copy()
    sig5['stop'] = np.minimum(sig5['stop'], sig5['entry'] * 0.95)
    n_widen = int((sig5['stop'] < sig['stop'] - 1e-12).sum())
    led5, daily5 = S.run_account(sig5, calendar, full_start, S.END,
                                 [(full_start, S.BENCH)], initial=INIT)
    led.to_csv(os.path.join(BASE, 'strategy_sim_ledger_300k.csv'), index=False)
    daily.to_csv(os.path.join(BASE, 'strategy_sim_daily_300k.csv'), index=False)
    led5.to_csv(os.path.join(BASE, 'strategy_sim_ledger_300k_stop5.csv'), index=False)
    daily5.to_csv(os.path.join(BASE, 'strategy_sim_daily_300k_stop5.csv'), index=False)

    csi = fetch_index('sh000985', 'index_sh000985.csv')
    hs = fetch_index('sh000300', 'index_sh000300.csv')
    print('csi', csi.date.min(), csi.date.max(), len(csi),
          'hs300', hs.date.min(), hs.date.max(), len(hs))

    out = {}
    out['full'] = metrics(daily, led, full_start, S.END)
    out['full5'] = metrics(daily5, led5, full_start, S.END)
    out['post2017'] = metrics(daily, led, '2017-01-01', S.END)
    out['pre2017'] = metrics(daily, led, full_start, '2016-12-31')
    out['n_widen'] = n_widen
    out['abandon'] = led[led.status != '成交'].abandon_reason.value_counts().to_dict()
    out['filled_by_form'] = led[led.status == '成交'].groupby('form').agg(
        n=('pnl', 'size'), pnl=('pnl', 'sum'), avg_r=('r_net', 'mean'),
        win=('pnl', lambda x: (x > 0).mean())).to_dict('index')
    out['reduced'] = int(led.reduced.sum()) if 'reduced' in led else None

    # 分年
    yearly = []
    for y in range(2009, 2027):
        a, b = f'{y}-01-01', f'{y}-12-31'
        if y == 2009: a = str(full_start.date())
        m = metrics(daily, led, a, min(b, str(S.END.date())))
        yearly.append(dict(year=y, strat=m['total'], hs300=idx_ret(hs, a, b),
                           csi=np.nan if y in (2016, 2017) else idx_ret(csi, a, b),
                           maxdd=m['maxdd'], n=m['n'],
                           win=m['win'], exposure=m['exposure'],
                           nav_end=m['nav_end']))
    out['yearly'] = yearly

    # 牛熊阶段
    phases = [
        ('牛市', '2009反弹', '2009-01-05', '2009-08-04'),
        ('震荡/熊', '2010-2012阴跌', '2010-11-11', '2012-12-03'),
        ('牛市', '2014-15杠杆牛', '2014-07-01', '2015-06-12'),
        ('熊市', '2015股灾+熔断', '2015-06-15', '2016-01-28'),
        ('震荡', '2016-2017慢牛震荡', '2016-02-01', '2017-12-29'),
        ('熊市', '2018熊市', '2018-01-02', '2018-12-28'),
        ('牛市', '2019-21结构牛', '2019-01-04', '2021-02-10'),
        ('熊市', '2021-24熊市', '2021-02-18', '2024-09-13'),
        ('牛市', '2024-09后反弹牛', '2024-09-24', '2026-12-17'),
    ]
    ph = []
    for kind, name, a, b in phases:
        m = metrics(daily, led, a, b)
        ph.append(dict(kind=kind, name=name, a=a, b=b, strat=m['total'],
                       hs300=idx_ret(hs, a, b), csi=idx_ret(csi, a, b),
                       maxdd=m['maxdd'], exposure=m['exposure'], n=m['n'],
                       avg_pos=m['avg_pos']))
    out['phases'] = ph

    # 市场状态归因（信号日状态定义逐日套用：用 mkt state）
    d2 = daily.copy(); d2['ret'] = d2.nav.pct_change()
    st = mkt.set_index('date')['state']
    d2['state'] = d2.date.map(st)
    attr = {}
    for sname, g in d2.groupby('state'):
        attr[sname] = dict(days=len(g), cum=float((1 + g.ret.fillna(0)).prod() - 1),
                           exposure=float(g.exposure.mean()))
    out['state_attr'] = attr

    # 现金闲置机会成本：若闲置现金跟沪深300，净值差（近似：逐日 ret + (1-exposure)*hs_ret）
    hs_s = hs.set_index('date')['close'].pct_change()
    d2['hs_ret'] = d2.date.map(hs_s).fillna(0)
    d2['ret_full'] = d2.ret.fillna(0) + (1 - d2.exposure.shift(1).fillna(0)) * d2.hs_ret
    out['cash_drag'] = dict(
        strat_cum=float(d2.nav.iloc[-1] / INIT - 1),
        with_cash_in_hs=float((1 + d2.ret_full).prod() - 1),
        hs_cum=idx_ret(hs, str(full_start.date()), str(S.END.date())))

    # ---------- 资金曲线图 ----------
    fig, axes = plt.subplots(3, 1, figsize=(13, 9), sharex=True,
                             gridspec_kw=dict(height_ratios=[3, 1, 1], hspace=0.08))
    ax = axes[0]
    ax.plot(daily.date, daily.nav / 1e4, color='#c0392b', lw=1.6,
            label=f"策略30万账户（期末{daily.nav.iloc[-1]/1e4:.1f}万）")
    ax.plot(daily5.date, daily5.nav / 1e4, color='#e67e22', lw=1.1, ls='--',
            label=f"止损5%下限档（期末{daily5.nav.iloc[-1]/1e4:.1f}万）")
    h = hs[(hs.date >= full_start) & (hs.date <= S.END)]
    ax.plot(h.date, INIT * h.close / float(hs[hs.date < full_start].close.iloc[-1]) / 1e4,
            color='#2471a3', lw=1.2, label='沪深300（30万满仓持有）')
    c = csi[(csi.date >= full_start) & (csi.date <= S.END)]
    if len(c):
        yv = INIT * c.close / float(c.close.iloc[0]) / 1e4
        yv = yv.where(c.date.diff().dt.days <= 30)  # 腾讯源2016-06~2017-03缺数，断线不连
        ax.plot(c.date, yv, color='#229954', lw=1.2,
                label='中证全指000985（2012-06起，30万满仓，2016-17源缺数断线）')
    for kind, name, a, b in phases:
        if kind == '牛市':
            ax.axvspan(pd.Timestamp(a), pd.Timestamp(b), color='#f9e79f', alpha=0.45)
    ax.set_yscale('log'); ax.set_ylabel('净值（万元，对数轴）')
    ax.set_title('三形态策略30万账户资金曲线 vs 指数（黄底=牛市区间）', fontsize=13)
    ax.legend(loc='upper left', fontsize=9); ax.grid(alpha=0.3, which='both')
    dd = daily.nav / daily.nav.cummax() - 1
    axes[1].fill_between(daily.date, dd * 100, 0, color='#c0392b', alpha=0.5)
    axes[1].set_ylabel('策略回撤%'); axes[1].grid(alpha=0.3)
    axes[2].fill_between(daily.date, daily.exposure * 100, 0, color='#2471a3', alpha=0.5)
    axes[2].set_ylabel('仓位%'); axes[2].grid(alpha=0.3)
    axes[2].xaxis.set_major_locator(mdates.YearLocator())
    axes[2].xaxis.set_major_formatter(mdates.DateFormatter('%Y'))
    fig.savefig(os.path.join(BASE, 'strategy_sim_equity.png'), dpi=150, bbox_inches='tight')
    plt.close(fig)

    # ---------- 抽样交易 ----------
    names = {}
    try:
        names = {r['symbol']: r['name'] for r in json.load(
            open(os.path.join(BASE, 'data', '_list.json')))}
    except Exception:
        pass
    filled = led[led.status == '成交'].reset_index(drop=True)
    rng = np.random.default_rng(42)
    rand_idx = sorted(rng.choice(len(filled), size=6, replace=False).tolist())
    worst = filled.nsmallest(2, 'r_net').index.tolist()
    best = filled.nlargest(2, 'r_net').index.tolist()
    out['samples'] = []
    def trade_info(i, tag):
        r = filled.iloc[i]
        return dict(tag=tag, sym=r.sym, name=names.get(r.sym, ''), form=r.form,
                    signal_date=str(pd.Timestamp(r.signal_date).date()),
                    buy_date=str(pd.Timestamp(r.buy_date).date()),
                    entry=float(r.entry), stop=float(r.stop),
                    exit_date=str(pd.Timestamp(r.exit_date).date()),
                    exit_price=float(r.exit_price), exit_reason=r.exit_reason,
                    shares=int(r.shares), pnl=float(r.pnl), r_net=float(r.r_net),
                    hold_days=float(r.hold_days))
    for i in rand_idx: out['samples'].append(trade_info(i, '随机'))
    for i in worst: out['samples'].append(trade_info(i, '大亏'))
    for i in best: out['samples'].append(trade_info(i, '大赚'))

    def kline_fig(idxs, fname, title):
        n = len(idxs); cols = 3 if n > 4 else 2; rows = int(np.ceil(n / cols))
        fig, axes = plt.subplots(rows, cols, figsize=(5.2 * cols, 3.6 * rows))
        axes = np.atleast_1d(axes).ravel()
        for ax, i in zip(axes, idxs):
            r = filled.iloc[i]; df = S.load_stock(r.sym); pos = df.attrs['pos']
            bi, ei = pos[pd.Timestamp(r.buy_date)], pos[pd.Timestamp(r.exit_date)]
            a, b = max(0, bi - 60), min(len(df), ei + 21)
            sub = df.iloc[a:b].reset_index(drop=True)
            for j, bar in enumerate(sub.itertuples()):
                col = '#c0392b' if bar.close >= bar.open else '#229954'
                ax.plot([j, j], [bar.low, bar.high], color=col, lw=0.7)
                ax.add_patch(Rectangle((j - 0.35, min(bar.open, bar.close)), 0.7,
                                       max(abs(bar.close - bar.open), 1e-9),
                                       color=col))
            bj, ej = bi - a, ei - a
            ax.scatter([bj], [r.entry], marker='^', s=110, color='#c0392b', zorder=5)
            ax.scatter([ej], [r.exit_price], marker='v', s=110, color='#2471a3', zorder=5)
            ax.axhline(r.stop, color='#e67e22', ls='--', lw=1)
            ax.annotate(f"买{r.entry:.2f}", (bj, r.entry), fontsize=8, color='#c0392b')
            ax.annotate(f"卖{r.exit_price:.2f}", (ej, r.exit_price), fontsize=8, color='#2471a3')
            ax.annotate(f"止损{r.stop:.2f}", (0, r.stop), fontsize=8, color='#e67e22')
            ax.set_title(f"{r.sym} {names.get(r.sym,'')} {r.form} "
                         f"{pd.Timestamp(r.buy_date).date()}→{pd.Timestamp(r.exit_date).date()}\n"
                         f"盈亏{r.pnl:+,.0f}元 {r.r_net:+.2f}R {r.exit_reason}", fontsize=10)
            ticks = np.linspace(0, len(sub) - 1, 4).astype(int)
            ax.set_xticks(ticks)
            ax.set_xticklabels([str(sub.date[t].date()) for t in ticks], fontsize=7)
            ax.grid(alpha=0.3)
        for ax in axes[n:]: ax.axis('off')
        fig.suptitle(title, fontsize=13)
        fig.tight_layout()
        fig.savefig(os.path.join(BASE, fname), dpi=150, bbox_inches='tight')
        plt.close(fig)
    kline_fig(rand_idx, 'strategy_sim_cases_random6.png',
              '随机抽样6笔完整交易（seed=42，前复权K线，红▲买入 蓝▼卖出 橙虚线止损）')
    kline_fig(worst + best, 'strategy_sim_cases_extreme.png',
              '大亏2笔（左）与大赚2笔（右）对照（前复权K线）')

    json.dump(out, open(os.path.join(BASE, 'strategy_sim_stats.json'), 'w'),
              ensure_ascii=False, indent=1, default=str)
    print(json.dumps(out, ensure_ascii=False, indent=1, default=str))

if __name__ == '__main__':
    main()
