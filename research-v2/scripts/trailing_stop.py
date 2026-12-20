#!/usr/bin/env python3
"""移动止盈变体研究：口径二账户层 + 信号层，三形态分别与组合cap5。

事前声明的变体（全部报告，不挑最好看的；多重比较意识）：
  base15   现行：protect=max(stop, 0.85*持仓期最高收盘)
  none     对照：只有失效位止损+到期（无移动止盈）
  dd10/dd12/dd20  回撤10%/12%/20%移动
  atr2/atr2.5/atr3  protect=max(stop, 最高收盘 - k*ATR14)，ATR用前一交易日值
  lock1    base15 + 最高收盘达+1R后保护线不低于成本
  lock2    base15 + 最高收盘达+2R后保护线不低于成本+0.5R
  lock12   base15 + 两段都加
  ma10/ma20 base15 + 收盘跌破MA10/MA20，次日开盘出
  time20   base15 + 买入后20个交易日最高收盘涨幅仍<+5%，次日开盘出
共14个变体。保护线一律只用昨日及以前信息（maxc/ATR/锁利触发均滞后一日生效），
无未来函数。退出其余规则同 systematic.py：T+1、低点触及protect按开盘/protect价、
到期收盘、一字跌停顺延。信号=executable_signals.csv冻结1009笔（原池，未扩退市池，
与strategy_sim同口径以便对照）；账户30万、风险1%、cap5、往返摩擦0.30%。
增益判定看全期与2017后是否一致，不以单段最优下结论。
"""
import os, json
import numpy as np, pandas as pd
import systematic as S

BASE = os.path.dirname(os.path.abspath(__file__))
INIT = 300_000.0
VARIANTS = ['base15','none','dd10','dd12','dd20','atr2','atr2.5','atr3',
            'lock1','lock2','lock12','ma10','ma20','time20']
LABEL = {'base15':'现行15%回撤','none':'无移动(对照)','dd10':'回撤10%','dd12':'回撤12%',
         'dd20':'回撤20%','atr2':'2×ATR','atr2.5':'2.5×ATR','atr3':'3×ATR',
         'lock1':'+1R锁成本','lock2':'+2R锁+0.5R','lock12':'两段锁利',
         'ma10':'跌破MA10出','ma20':'跌破MA20出','time20':'20日时间止损'}

# ---- 指标预计算（ATR14简单均值、MA），挂到缓存df上 ----
def prep(df):
    if 'atr14' in df.columns:
        return df
    pc = df.close.shift(1)
    tr = pd.concat([df.high-df.low, (df.high-pc).abs(), (df.low-pc).abs()], axis=1).max(axis=1)
    df['atr14'] = tr.rolling(14).mean()
    df['ma10'] = df.close.rolling(10).mean()
    df['ma20'] = df.close.rolling(20).mean()
    return df

def protect_price(var, entry, stop, maxc, atr_prev):
    u = entry - stop
    if var == 'none':
        return stop
    if var.startswith('dd'):
        return max(stop, (1 - float(var[2:])/100) * maxc)
    if var.startswith('atr'):
        if pd.isna(atr_prev):
            return stop
        return max(stop, maxc - float(var[3:]) * atr_prev)
    p = max(stop, 0.85 * maxc)   # lock/ma/time 都叠在现行15%之上
    if var in ('lock1','lock12') and maxc >= entry + u:
        p = max(p, entry)
    if var in ('lock2','lock12') and maxc >= entry + 2*u:
        p = max(p, entry + 0.5*u)
    return p

class Pos:
    """单笔持仓退出状态机，信号层与账户层共用。"""
    def __init__(self, var, sym, form, entry, stop, buy_idx, expiry_idx):
        self.var, self.sym, self.form = var, sym, form
        self.entry, self.stop = entry, stop
        self.buy_idx, self.expiry_idx = buy_idx, expiry_idx
        self.maxc = entry
        self.pending = ''        # 一字跌停顺延原因
        self.next_open = ''      # MA/时间触发，次日开盘出
        self.last_close = entry
    def on_buy_day_close(self, close):
        self.last_close = close
        if self.form != '平台':
            self.maxc = max(self.maxc, close)
    def step(self, df, i):
        """第i根bar（买入日之后）。返回 (exit_price, reason) 或 None。"""
        self.last_close = float(df.close[i])
        if self.pending or self.next_open:
            if S.oneword_limit(df, i, self.sym, -1):
                return None
            reason = (self.pending + '，顺延至今日开盘') if self.pending else self.next_open
            return float(df.open[i]), reason
        if i > self.expiry_idx:
            return self.last_close, '到期后首个行情日收盘（异常）'
        atr_prev = float(df.atr14[i-1]) if i >= 1 else np.nan
        protect = protect_price(self.var, self.entry, self.stop, self.maxc, atr_prev)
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
        # 收盘后更新 maxc，并检查 MA/时间触发（次日开盘执行，无未来函数）
        self.maxc = max(self.maxc, float(df.close[i]))
        if self.var in ('ma10','ma20'):
            ma = float(df[self.var][i])
            if pd.notna(ma) and df.close[i] < ma:
                self.next_open = f'收盘跌破{self.var.upper()}，次日开盘'
        elif self.var == 'time20' and i == self.buy_idx + 20:
            if self.maxc < self.entry * 1.05:
                self.next_open = '20日未达+5%，次日开盘'
        return None

def signal_level(sig, var):
    rows = []
    for s in sig.itertuples():
        if s.csv_skip:
            continue
        df = prep(S.load_stock(s.sym))
        p = Pos(var, s.sym, s.form, s.entry, s.stop, s.buy_idx, s.expiry_idx)
        p.on_buy_day_close(float(df.close[s.buy_idx]))
        exit_i = exit_p = reason = None
        for i in range(s.buy_idx + 1, len(df)):
            r = p.step(df, i)
            if r:
                exit_i, (exit_p, reason) = i, r
                break
        if exit_i is None:
            exit_i, exit_p, reason = len(df)-1, float(df.close[len(df)-1]), '数据末端'
        u = s.entry - s.stop
        # 净R：往返0.30%按入场本金近似（同executable中性档口径）
        r_gross = (exit_p - s.entry) / u
        r_net = r_gross - 0.003 * s.entry / u
        rows.append(dict(signal_id=s.signal_id, sym=s.sym, form=s.form,
                         signal_date=s.signal_date, buy_date=s.buy_date,
                         exit_date=df.date[exit_i], entry=s.entry, stop=s.stop,
                         exit_price=exit_p, reason=reason, r_gross=r_gross, r_net=r_net,
                         hold_bars=exit_i - s.buy_idx))
    return pd.DataFrame(rows)

def run_account(sig, calendar, var, initial=INIT):
    cal = [d for d in calendar if pd.Timestamp('2009-01-01') <= d <= S.END]
    by_buy = {}
    for s in sig.itertuples():
        by_buy.setdefault(s.buy_date, []).append(s)
    cash = prev_nav = float(initial)
    positions = []   # dict(pos=Pos, shares, signal_id, sym, form, buy_date, entry, stop)
    ledger = {}
    daily_rows = []
    for d in cal:
        buy_amt = sell_amt = 0.0
        for s in by_buy.get(d, []):
            row = dict(signal_id=s.signal_id, sym=s.sym, form=s.form,
                       signal_date=s.signal_date, buy_date=s.buy_date,
                       entry=s.entry, stop=s.stop, status='', abandon_reason='',
                       shares=0, reduced=False, buy_notional=0.0, buy_fee=0.0,
                       exit_date=pd.NaT, exit_price=np.nan, exit_reason='',
                       sell_notional=0.0, sell_fee=0.0, pnl=np.nan,
                       r_net=np.nan, hold_days=np.nan)
            ledger[s.signal_id] = row
            df = prep(S.load_stock(s.sym))
            if S.oneword_limit(df, s.buy_idx, s.sym, +1):
                row.update(status='放弃', abandon_reason='一字涨停'); continue
            if s.entry <= s.stop:
                row.update(status='放弃', abandon_reason='开盘破止损'); continue
            if any(p['sym'] == s.sym for p in positions):
                row.update(status='放弃', abandon_reason='同股持仓中'); continue
            if len(positions) >= 5:
                row.update(status='放弃', abandon_reason='满仓（持仓上限）'); continue
            intended = int(prev_nav * 0.01 / (s.entry - s.stop) // 100) * 100
            if intended < 100:
                row.update(status='放弃', abandon_reason='风险额不足一手'); continue
            affordable = int(cash / (100 * s.entry * 1.0015)) * 100
            shares = min(intended, affordable)
            if shares < 100:
                row.update(status='放弃', abandon_reason='现金不足'); continue
            notional, fee = shares * s.entry, shares * s.entry * 0.0015
            cash -= notional + fee; buy_amt += notional
            row.update(status='成交', shares=shares, reduced=bool(shares < intended),
                       buy_notional=notional, buy_fee=fee)
            positions.append(dict(pos=Pos(var, s.sym, s.form, s.entry, s.stop,
                                          s.buy_idx, s.expiry_idx),
                                  shares=shares, signal_id=s.signal_id, sym=s.sym,
                                  form=s.form, buy_date=s.buy_date,
                                  entry=s.entry, stop=s.stop))
        still = []
        for p in positions:
            df = prep(S.load_stock(p['sym']))
            if p['buy_date'] == d:
                p['pos'].on_buy_day_close(float(df.close[p['pos'].buy_idx]))
                still.append(p); continue
            i = df.attrs['pos'].get(d)
            if i is None:
                still.append(p); continue
            r = p['pos'].step(df, i)
            if r is None:
                still.append(p); continue
            exit_price, reason = r
            sell_notional = p['shares'] * exit_price
            sell_fee = sell_notional * 0.0015
            cash += sell_notional - sell_fee; sell_amt += sell_notional
            row = ledger[p['signal_id']]
            pnl = sell_notional - sell_fee - row['buy_notional'] - row['buy_fee']
            row.update(exit_date=d, exit_price=exit_price, exit_reason=reason,
                       sell_notional=sell_notional, sell_fee=sell_fee, pnl=pnl,
                       r_net=pnl / (p['shares'] * (p['entry'] - p['stop'])),
                       hold_days=(d - p['buy_date']).days)
        positions = still
        mv = sum(p['shares'] * p['pos'].last_close for p in positions)
        nav = cash + mv
        daily_rows.append(dict(date=d, cash=cash, holdings_mv=mv, nav=nav, buy_notional=buy_amt, sell_notional=sell_amt,
                               n_positions=len(positions),
                               exposure=mv/nav if nav > 0 else 0.0))
        prev_nav = nav
    for p in positions:
        ledger[p['signal_id']]['status'] = '成交（期末未平仓）'
    led = pd.DataFrame([ledger[k] for k in ledger]).sort_values(
        ['buy_date','signal_date','sym']).reset_index(drop=True)
    return led, pd.DataFrame(daily_rows)

def stats_signal(df):
    def agg(sub):
        if not len(sub):
            return dict(n=0)
        cur = mx = 0
        for x in sub.sort_values('exit_date').r_net:
            cur = cur + 1 if x <= 0 else 0; mx = max(mx, cur)
        return dict(n=len(sub), r=float(sub.r_net.mean()),
                    win=float((sub.r_net > 0).mean()), streak=int(mx),
                    hold=float(sub.hold_bars.median()),
                    total_r=float(sub.r_net.sum()))
    out = {'全部': agg(df)}
    for f in ['平台','VCP','trough']:
        out[f] = agg(df[df.form == f])
    post = df[df.buy_date >= '2017-01-01']
    out['2017后'] = agg(post)
    for f in ['平台','VCP','trough']:
        out[f+'_2017后'] = agg(post[post.form == f])
    return out

def stats_account(led, daily):
    full = S.segment_metrics(daily, led, daily.date.iloc[0], S.END, initial=INIT)
    post = S.segment_metrics(daily, led, '2017-01-01', S.END, initial=INIT)
    taken = led[led.status.str.startswith('成交') & led.pnl.notna()]
    hold = float((taken.exit_date - taken.buy_date).dt.days.median())
    return dict(end_nav=full['end_nav'], ann=full['ann'], maxdd=full['maxdd'],
                sharpe=full['sharpe'], n=full['n_closed'], win=full['win'],
                streak=full['max_consec_loss'], mean_r=full['mean_r_net'],
                exposure=full['avg_exposure'], hold_med_days=hold,
                ann17=post['ann'], sharpe17=post['sharpe'], maxdd17=post['maxdd'],
                mean_r17=post['mean_r_net'], win17=post['win'], n17=post['n_closed'])

def main():
    mkt = S.load_market()
    calendar = list(mkt['date'])
    sig = S.load_signals(mkt)
    results = {}
    for var in VARIANTS:
        sl = signal_level(sig, var)
        led, daily = run_account(sig, calendar, var)
        results[var] = dict(signal=stats_signal(sl), account=stats_account(led, daily))
        sl.to_csv(os.path.join(BASE, f'trailing_signals_{var}.csv'), index=False)
        daily.to_csv(os.path.join(BASE, f'trailing_daily_{var}.csv'), index=False)
        a = results[var]['account']; s = results[var]['signal']['全部']
        print(f"{var:8s} 信号层R{s['r']:+.3f} 胜率{s['win']:.0%} | 账户 年化{a['ann']:+.1%} "
              f"回撤{a['maxdd']:.1%} 夏普{a['sharpe']:.2f} 期末{a['end_nav']/1e4:.0f}万 "
              f"成交{a['n']} | 2017后年化{a['ann17']:+.1%} 夏普{a['sharpe17']:.2f}")
    # 基准复核：应与 strategy_sim 30万基准一致
    b = results['base15']['account']
    print(f"基准复核 期末{b['end_nav']:,.0f}（strategy_sim 1,612,276）成交{b['n']}（338）")
    with open(os.path.join(BASE, 'trailing_stop_stats.json'), 'w') as f:
        json.dump(results, f, ensure_ascii=False, indent=1)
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
    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    # 1 净值曲线（挑代表性变体画，其余在表里）
    ax = axes[0,0]
    for var in ['base15','none','dd10','dd20','atr2.5','lock12','ma20','time20']:
        d = pd.read_csv(os.path.join(BASE, f'trailing_daily_{var}.csv'), parse_dates=['date'])
        lw = 2.2 if var == 'base15' else 1.2
        ax.plot(d.date, d.nav/1e4, lw=lw, label=LABEL[var])
    ax.set_yscale('log'); ax.set_ylabel('净值（万元，对数轴）')
    ax.set_title('账户净值：代表性变体（粗线=现行15%）'); ax.legend(fontsize=8); ax.grid(alpha=.3)
    # 2 全期 vs 2017后 年化
    ax = axes[0,1]
    x = np.arange(len(VARIANTS)); w = 0.38
    ax.bar(x-w/2, [results[v]['account']['ann']*100 for v in VARIANTS], w, label='全期年化')
    ax.bar(x+w/2, [results[v]['account']['ann17']*100 for v in VARIANTS], w, label='2017后年化')
    ax.axhline(results['base15']['account']['ann']*100, color='r', ls='--', lw=1)
    ax.set_xticks(x); ax.set_xticklabels([LABEL[v] for v in VARIANTS], rotation=40, ha='right', fontsize=8)
    ax.set_ylabel('年化 %'); ax.set_title('账户年化：全期 vs 2017后（红虚线=现行全期）')
    ax.legend(fontsize=8); ax.grid(alpha=.3, axis='y')
    # 3 信号层分形态R
    ax = axes[1,0]
    forms = ['平台','VCP','trough']
    for j, f in enumerate(forms):
        ax.bar(x + (j-1)*0.26, [results[v]['signal'][f]['r'] for v in VARIANTS], 0.26, label=f)
    ax.axhline(0, color='k', lw=.8)
    ax.set_xticks(x); ax.set_xticklabels([LABEL[v] for v in VARIANTS], rotation=40, ha='right', fontsize=8)
    ax.set_ylabel('平均净R/笔'); ax.set_title('信号层分形态平均R（全部信号，净摩擦）')
    ax.legend(fontsize=8); ax.grid(alpha=.3, axis='y')
    # 4 回撤 vs 夏普
    ax = axes[1,1]
    for v in VARIANTS:
        a = results[v]['account']
        ax.scatter(-a['maxdd']*100, a['sharpe'], s=90 if v=='base15' else 55,
                   marker='*' if v=='base15' else 'o')
        ax.annotate(LABEL[v], (-a['maxdd']*100, a['sharpe']), fontsize=8,
                    xytext=(4,4), textcoords='offset points')
    ax.set_xlabel('最大回撤 %（越左越好）'); ax.set_ylabel('夏普（越高越好）')
    ax.set_title('账户风险收益：回撤 vs 夏普（星=现行）'); ax.grid(alpha=.3)
    fig.tight_layout()
    fig.savefig(os.path.join(BASE, 'trailing_stop_compare.png'), dpi=150)
    plt.close(fig)

if __name__ == '__main__':
    main()
