#!/usr/bin/env python3
"""浮盈加仓 + 风险预算档位研究（口径二账户层）。

事前声明变体（全部报告，不挑最好看的）：
  风险档（无加仓）：1% / 1.25% / 1.5% / 2%
  浮盈加仓（风险1%与1.5%两档各测）：+1R加半份 / +2R加半份 / +1R加一份 / +2R加一份
共12个组合。基准=风险1%无加仓（30万、cap5、15%回撤移动止盈/60日、往返摩擦0.30%），
应复现 strategy_sim 期末1,612,276元/338笔。

加仓规则（事前写死，无未来函数）：
  - 触发：持仓期某日收盘价 >= 入场价 + k*(入场价-失效位)，k=1或2；每笔最多加一次。
  - 执行：次一交易日开盘价加仓；开盘已跌回成本及以下则放弃（不重试）。
  - 数量：半份=原股数50%、一份=原股数100%，向下取整到100股；不足一手或现金不足则
    缩减/放弃，如实记录。加仓不占新名额（cap5按持仓只数）。
  - 加仓后止损地板上抬至原入场成本：protect=max(成本, 0.85*持仓期最高收盘)。
    未加仓前 protect=max(失效位, 0.85*最高收盘)，同现行。
  - T+1：加仓当日若触发退出，只卖原股数，新股次日开盘卖（一字跌停顺延）。
  - 费用：加仓买入与卖出各收单边0.15%。
  - R口径：盈亏 / (原股数*(入场价-失效位))，与基准可比；总风险敞口另报
    （每日 sum(总股数*max(收盘-protect,0))/净值 的均值与最大值）。
信号=executable_signals.csv冻结1009笔（原池，与strategy_sim/trailing_stop同口径）。
增益判定看全期与2017后是否双段同向，不以单段最优下结论。
"""
import os, json
import numpy as np, pandas as pd
import systematic as S

BASE = os.path.dirname(os.path.abspath(__file__))
INIT = 300_000.0
FEE = 0.0015

# (key, 风险, 触发R or None, 加仓比例)
VARIANTS = [
    ('r100', 0.010, None, 0), ('r125', 0.0125, None, 0),
    ('r150', 0.015, None, 0), ('r200', 0.020, None, 0),
    ('r100_p1h', 0.010, 1, 0.5), ('r100_p2h', 0.010, 2, 0.5),
    ('r100_p1f', 0.010, 1, 1.0), ('r100_p2f', 0.010, 2, 1.0),
    ('r150_p1h', 0.015, 1, 0.5), ('r150_p2h', 0.015, 2, 0.5),
    ('r150_p1f', 0.015, 1, 1.0), ('r150_p2f', 0.015, 2, 1.0),
]
LABEL = {'r100': '风险1%基准', 'r125': '风险1.25%', 'r150': '风险1.5%', 'r200': '风险2%',
         'r100_p1h': '1% +1R加半份', 'r100_p2h': '1% +2R加半份',
         'r100_p1f': '1% +1R加一份', 'r100_p2f': '1% +2R加一份',
         'r150_p1h': '1.5% +1R加半份', 'r150_p2h': '1.5% +2R加半份',
         'r150_p1f': '1.5% +1R加一份', 'r150_p2f': '1.5% +2R加一份'}


class PPos:
    """持仓退出状态机：现行15%移动止盈 + 可上抬的止损地板。"""
    def __init__(self, sym, form, entry, stop, buy_idx, expiry_idx):
        self.sym, self.form = sym, form
        self.entry, self.stop = entry, stop
        self.floor = stop
        self.buy_idx, self.expiry_idx = buy_idx, expiry_idx
        self.maxc = entry
        self.pending = ''
        self.last_close = entry

    @property
    def protect(self):
        return max(self.floor, 0.85 * self.maxc)

    def on_buy_day_close(self, close):
        self.last_close = close
        if self.form != '平台':
            self.maxc = max(self.maxc, close)

    def step(self, df, i):
        self.last_close = float(df.close[i])
        if self.pending:
            if S.oneword_limit(df, i, self.sym, -1):
                return None
            return float(df.open[i]), self.pending + '，顺延至今日开盘'
        if i > self.expiry_idx:
            return self.last_close, '到期后首个行情日收盘（异常）'
        protect = self.protect
        if df.low[i] <= protect:
            if S.oneword_limit(df, i, self.sym, -1):
                self.pending = '止损/移动止盈触发但一字跌停'
                return None
            return (float(df.open[i]) if df.open[i] < protect else float(protect)), '止损/移动止盈'
        if i == self.expiry_idx:
            if S.oneword_limit(df, i, self.sym, -1):
                self.pending = '到期但一字跌停'
                return None
            return float(df.close[i]), '到期'
        self.maxc = max(self.maxc, float(df.close[i]))
        return None


def run_account(sig, calendar, risk, trig_r, add_frac, initial=INIT,
                raise_floor=True):
    cal = [d for d in calendar if pd.Timestamp('2009-01-01') <= d <= S.END]
    by_buy = {}
    for s in sig.itertuples():
        by_buy.setdefault(s.buy_date, []).append(s)
    cash = prev_nav = float(initial)
    positions = []
    ledger = {}
    daily_rows = []
    add_stats = dict(triggered=0, executed=0, skipped_open=0, skipped_lot=0,
                     skipped_cash=0, reduced=0, add_notional=0.0,
                     max_add_downside_pct=0.0)

    def close_ledger(p, d, exit_price, reason):
        row = ledger[p['signal_id']]
        pnl = p['sell_proceeds'] - row['buy_notional'] - row['buy_fee'] \
            - p['add_notional'] - p['add_fee']
        row.update(exit_date=d, exit_price=exit_price, exit_reason=reason,
                   sell_notional=p['sell_notional'], sell_fee=p['sell_fee'],
                   pnl=pnl,
                   r_net=pnl / (p['shares0'] * (p['entry'] - p['stop'])),
                   hold_days=(d - p['buy_date']).days,
                   add_shares=p['add_shares'], add_price=p['add_price'],
                   add_date=p['add_date'])

    for d in cal:
        buy_amt = sell_amt = 0.0
        # ---- 新信号买入 ----
        for s in by_buy.get(d, []):
            row = dict(signal_id=s.signal_id, sym=s.sym, form=s.form,
                       signal_date=s.signal_date, buy_date=s.buy_date,
                       entry=s.entry, stop=s.stop, status='', abandon_reason='',
                       shares=0, reduced=False, buy_notional=0.0, buy_fee=0.0,
                       exit_date=pd.NaT, exit_price=np.nan, exit_reason='',
                       sell_notional=0.0, sell_fee=0.0, pnl=np.nan,
                       r_net=np.nan, hold_days=np.nan,
                       add_shares=0, add_price=np.nan, add_date=pd.NaT)
            ledger[s.signal_id] = row
            df = S.load_stock(s.sym)
            if S.oneword_limit(df, s.buy_idx, s.sym, +1):
                row.update(status='放弃', abandon_reason='一字涨停'); continue
            if s.entry <= s.stop:
                row.update(status='放弃', abandon_reason='开盘破止损'); continue
            if any(p['sym'] == s.sym for p in positions):
                row.update(status='放弃', abandon_reason='同股持仓中'); continue
            if len(positions) >= 5:
                row.update(status='放弃', abandon_reason='满仓（持仓上限）'); continue
            intended = int(prev_nav * risk / (s.entry - s.stop) // 100) * 100
            if intended < 100:
                row.update(status='放弃', abandon_reason='风险额不足一手'); continue
            affordable = int(cash / (100 * s.entry * (1 + FEE))) * 100
            shares = min(intended, affordable)
            if shares < 100:
                row.update(status='放弃', abandon_reason='现金不足'); continue
            notional, fee = shares * s.entry, shares * s.entry * FEE
            cash -= notional + fee; buy_amt += notional
            row.update(status='成交', shares=shares,
                       reduced=bool(shares < intended),
                       buy_notional=notional, buy_fee=fee)
            positions.append(dict(
                pos=PPos(s.sym, s.form, s.entry, s.stop, s.buy_idx, s.expiry_idx),
                shares0=shares, shares_new=0, signal_id=s.signal_id, sym=s.sym,
                form=s.form, buy_date=s.buy_date, entry=s.entry, stop=s.stop,
                add_pending=False, add_done=False, add_shares=0,
                add_price=np.nan, add_date=pd.NaT, add_notional=0.0,
                add_fee=0.0, sell_proceeds=0.0, sell_notional=0.0,
                sell_fee=0.0, pending_new_exit=''))
        # ---- 持仓推进：加仓执行 / 退出 / 触发检查 ----
        still = []
        for p in positions:
            df = S.load_stock(p['sym'])
            pos = p['pos']
            if p['buy_date'] == d:
                pos.on_buy_day_close(float(df.close[pos.buy_idx]))
                if trig_r and float(df.close[pos.buy_idx]) >= \
                        p['entry'] + trig_r * (p['entry'] - p['stop']):
                    p['add_pending'] = True
                    add_stats['triggered'] += 1
                still.append(p); continue
            i = df.attrs['pos'].get(d)
            if i is None:
                still.append(p); continue
            # 新股T+1锁定后的顺延退出
            if p['pending_new_exit']:
                pos.last_close = float(df.close[i])
                if S.oneword_limit(df, i, p['sym'], -1):
                    still.append(p); continue
                xp = float(df.open[i])
                sn = p['shares_new'] * xp; sf = sn * FEE
                cash += sn - sf; sell_amt += sn
                p['sell_proceeds'] += sn - sf
                p['sell_notional'] += sn; p['sell_fee'] += sf
                close_ledger(p, d, xp, p['pending_new_exit'] + '（新股T+1次日开盘）')
                continue
            # 加仓执行（开盘）
            if p['add_pending']:
                p['add_pending'] = False
                p['add_done'] = True
                open_p = float(df.open[i])
                if open_p <= p['entry']:
                    add_stats['skipped_open'] += 1
                elif S.oneword_limit(df, i, p['sym'], +1):
                    add_stats['skipped_cash'] += 1  # 一字涨停买不进，归入未执行
                else:
                    want = int(p['shares0'] * add_frac // 100) * 100
                    if want < 100:
                        add_stats['skipped_lot'] += 1
                    else:
                        affordable = int(cash / (100 * open_p * (1 + FEE))) * 100
                        add_sh = min(want, affordable)
                        if add_sh < 100:
                            add_stats['skipped_cash'] += 1
                        else:
                            if add_sh < want:
                                add_stats['reduced'] += 1
                            an = add_sh * open_p; af = an * FEE
                            cash -= an + af; buy_amt += an
                            p['shares_new'] = add_sh
                            p['add_shares'] = add_sh
                            p['add_price'] = open_p
                            p['add_date'] = d
                            p['add_notional'] = an; p['add_fee'] = af
                            if raise_floor:
                                pos.floor = p['entry']  # 止损地板上抬至原成本
                            add_stats['executed'] += 1
                            add_stats['add_notional'] += an
                            downside = add_sh * (open_p - p['entry']) / prev_nav
                            add_stats['max_add_downside_pct'] = max(
                                add_stats['max_add_downside_pct'], downside)
            r = pos.step(df, i)
            if r is None:
                if trig_r and not p['add_done'] and not p['add_pending'] and \
                        float(df.close[i]) >= p['entry'] + trig_r * (p['entry'] - p['stop']):
                    p['add_pending'] = True
                    add_stats['triggered'] += 1
                still.append(p); continue
            exit_price, reason = r
            if p['shares_new'] and p['add_date'] == d:
                # 当日加仓的新股锁定，只卖原股数
                sn = p['shares0'] * exit_price; sf = sn * FEE
                cash += sn - sf; sell_amt += sn
                p['sell_proceeds'] += sn - sf
                p['sell_notional'] += sn; p['sell_fee'] += sf
                p['pending_new_exit'] = reason
                still.append(p); continue
            total_sh = p['shares0'] + p['shares_new']
            sn = total_sh * exit_price; sf = sn * FEE
            cash += sn - sf; sell_amt += sn
            p['sell_proceeds'] += sn - sf
            p['sell_notional'] += sn; p['sell_fee'] += sf
            close_ledger(p, d, exit_price, reason)
        positions = still
        mv = sum((p['shares0'] + p['shares_new']) * p['pos'].last_close
                 for p in positions)
        nav = cash + mv
        risk_exp = sum((p['shares0'] + p['shares_new']) *
                       max(p['pos'].last_close - p['pos'].protect, 0.0)
                       for p in positions) / nav if nav > 0 else 0.0
        daily_rows.append(dict(date=d, cash=cash, holdings_mv=mv, nav=nav,
                               buy_notional=buy_amt, sell_notional=sell_amt,
                               n_positions=len(positions),
                               exposure=mv / nav if nav > 0 else 0.0,
                               risk_exposure=risk_exp))
        prev_nav = nav
    for p in positions:
        ledger[p['signal_id']]['status'] = '成交（期末未平仓）'
    led = pd.DataFrame([ledger[k] for k in ledger]).sort_values(
        ['buy_date', 'signal_date', 'sym']).reset_index(drop=True)
    return led, pd.DataFrame(daily_rows), add_stats


def stats(led, daily, add_stats):
    segs = {'full': (daily.date.iloc[0], S.END),
            'pre17': ('2009-01-01', '2016-12-31'),
            'post17': ('2017-01-01', S.END),
            'era09_16': ('2009-01-01', '2016-12-31'),
            'era17_23': ('2017-01-01', '2023-12-31'),
            'era24_26': ('2024-01-01', S.END)}
    out = {}
    for k, (a, b) in segs.items():
        m = S.segment_metrics(daily, led, a, b, initial=INIT)
        out[k] = dict(ann=m['ann'], maxdd=m['maxdd'], sharpe=m['sharpe'],
                      end_nav=m['end_nav'], n=m['n_closed'], win=m['win'],
                      streak=m['max_consec_loss'], mean_r=m['mean_r_net'],
                      exposure=m['avg_exposure'])
    taken = led[led.status.str.startswith('成交') & led.pnl.notna()]
    out['hold_med_days'] = float((taken.exit_date - taken.buy_date).dt.days.median())
    out['risk_exp_mean'] = float(daily.risk_exposure.mean())
    out['risk_exp_max'] = float(daily.risk_exposure.max())
    out['add'] = add_stats
    out['n_filled'] = int(len(taken))
    return out


def main():
    mkt = S.load_market()
    calendar = list(mkt['date'])
    sig = S.load_signals(mkt)
    results = {}
    for key, risk, trig, frac in VARIANTS:
        led, daily, add_stats = run_account(sig, calendar, risk, trig, frac)
        results[key] = stats(led, daily, add_stats)
        led.to_csv(os.path.join(BASE, f'pyramiding_ledger_{key}.csv'), index=False)
        daily.to_csv(os.path.join(BASE, f'pyramiding_daily_{key}.csv'), index=False)
        f, p = results[key]['full'], results[key]['post17']
        a = add_stats
        print(f"{key:12s} 年化{f['ann']:+.2%} 回撤{f['maxdd']:.1%} 夏普{f['sharpe']:.2f} "
              f"期末{f['end_nav']/1e4:.0f}万 成交{f['n']} 胜率{f['win']:.0%} 连亏{f['streak']} "
              f"| 2017后 年化{p['ann']:+.2%} 夏普{p['sharpe']:.2f} 回撤{p['maxdd']:.1%} "
              f"| 加仓{a['executed']}/{a['triggered']}")
    b = results['r100']['full']
    print(f"基准复核 期末{b['end_nav']:,.0f}（strategy_sim 1,612,276）成交{b['n']}（338）")
    with open(os.path.join(BASE, 'pyramiding_stats.json'), 'w') as fh:
        json.dump(results, fh, ensure_ascii=False, indent=1, default=str)
    make_plot(results)
    print('done')


def make_plot(results):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import matplotlib.font_manager as fm
    fm.fontManager.addfont('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
    plt.rcParams['font.family'] = 'Noto Sans CJK JP'
    plt.rcParams['axes.unicode_minus'] = False
    keys = [v[0] for v in VARIANTS]
    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    ax = axes[0, 0]
    for k in ['r100', 'r125', 'r150', 'r200']:
        d = pd.read_csv(os.path.join(BASE, f'pyramiding_daily_{k}.csv'),
                        parse_dates=['date'])
        ax.plot(d.date, d.nav / 1e4, lw=2 if k == 'r100' else 1.3, label=LABEL[k])
    ax.set_yscale('log'); ax.set_ylabel('净值（万元，对数轴）')
    ax.set_title('风险预算四档净值（无加仓）'); ax.legend(fontsize=9); ax.grid(alpha=.3)
    ax = axes[0, 1]
    for k in ['r150', 'r150_p1h', 'r150_p2h', 'r150_p1f', 'r150_p2f', 'r100']:
        d = pd.read_csv(os.path.join(BASE, f'pyramiding_daily_{k}.csv'),
                        parse_dates=['date'])
        ax.plot(d.date, d.nav / 1e4, lw=2 if k in ('r100', 'r150') else 1.3,
                ls='--' if k == 'r100' else '-', label=LABEL[k])
    ax.set_yscale('log'); ax.set_ylabel('净值（万元，对数轴）')
    ax.set_title('风险1.5%下浮盈加仓四档 vs 不加仓（虚线=1%基准）')
    ax.legend(fontsize=9); ax.grid(alpha=.3)
    ax = axes[1, 0]
    x = np.arange(len(keys)); w = 0.38
    ax.bar(x - w / 2, [results[k]['full']['ann'] * 100 for k in keys], w, label='全期年化')
    ax.bar(x + w / 2, [results[k]['post17']['ann'] * 100 for k in keys], w, label='2017后年化')
    ax.axhline(results['r100']['full']['ann'] * 100, color='r', ls='--', lw=1)
    ax.set_xticks(x)
    ax.set_xticklabels([LABEL[k] for k in keys], rotation=40, ha='right', fontsize=8)
    ax.set_ylabel('年化 %'); ax.set_title('年化：全期 vs 2017后（红虚线=1%基准全期）')
    ax.legend(fontsize=9); ax.grid(alpha=.3, axis='y')
    ax = axes[1, 1]
    for k in keys:
        f = results[k]['full']
        ax.scatter(-f['maxdd'] * 100, f['sharpe'], s=110 if k == 'r100' else 60,
                   marker='*' if k == 'r100' else 'o')
        ax.annotate(LABEL[k], (-f['maxdd'] * 100, f['sharpe']), fontsize=8,
                    xytext=(4, 4), textcoords='offset points')
    ax.set_xlabel('最大回撤 %（越左越好）'); ax.set_ylabel('夏普（越高越好）')
    ax.set_title('风险收益：回撤 vs 夏普（星=1%基准）'); ax.grid(alpha=.3)
    fig.tight_layout()
    fig.savefig(os.path.join(BASE, 'pyramiding_compare.png'), dpi=150)
    plt.close(fig)


if __name__ == '__main__':
    main()
