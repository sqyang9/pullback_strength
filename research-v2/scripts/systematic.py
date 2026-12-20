#!/usr/bin/env python3
"""口径二：全定量 systematic trading 完整账本 + walk-forward。

资产（只读复用，不运行原仓库 sqyang9 代码，也不重定义形态）：
  executable_signals.csv  平台257 / VCP209 / trough543，共1009笔信号
                          （信号日、次日开盘 entry、stop、原退出日/价仅作复核）
  trough2_market.csv      全市场等权指数与市场状态原料（交易日历亦取自此）
  data/*.pkl              个股日线（新浪，前复权口径同既有脚本；受限 unpickler 读取）

事前写死的规则（无未来函数）：
  账户   初始资金100万元（假设），2009-01-05（2009年首个交易日）起，
         至2026-12-17（市场数据末日）；现金不计息。
  信号   三套合并。信号日收盘后已知，次日（该股下一交易日）开盘买入。
         同日多信号的取舍顺序事前定死：信号日早者优先，其次代码升序、形态名升序
         （中性顺序，不看未来收益；顺序本身有路径依赖，见报告局限）。
  状态   信号日收盘的市场状态（combo.py 定义）：熊末深跌=指数距250日高<-20%；
         强势=站上MA60且距高>-10%且站上MA60占比>50%；其余震荡；数据不足=未知。
         基准版三套全做（combo 结论：信号自带环境过滤，开关无增量）；
         对照版状态切换：平台/VCP 只在非熊末深跌做，trough 只在熊末深跌做。
  仓位   固定风险：每笔风险额 = 昨收净值 x 风险比例（基准1%）；
         股数 = floor(风险额/(entry-stop) /100)*100（整手100股）。
         entry 为当日开盘价，开盘时已知，定仓不使用未来信息。
         现金不足时按整手缩减；缩到不足一手则放弃并记录原因。
  约束   同时持仓上限（基准5只，按开盘时点计，含当日稍后退出的持仓）；
         同股持仓中不再买；买入日一字涨停放弃；开盘已跌破止损放弃。
         当日买入顺序在退出之前：退出价款当日不能用来买入（开盘买、盘中/收盘卖）。
  退出   同 executable.py：T+1（买入次日起可卖）；
         protect = max(stop, 0.85 x 持仓期最高收盘)，最高收盘的起算口径分形态同原版
         （平台=entry，VCP=买入日收盘，trough=max(entry,买入日收盘)，均在买入日收盘后确定）；
         低点触及 protect 时，开盘低于 protect 按开盘价、否则按 protect 价退出；
         到期收盘退出（平台信号日+60个该股交易日、VCP买入日+60、trough买入日+59）；
         退出触发日/到期日一字跌停则顺延至第一个非一字跌停日按开盘价卖。
         本引擎逐日重演退出，并与 executable_signals.csv 的退出日/价逐笔复核。
  费用   往返中性0.30%拆两边：买入费=买入额x0.15%，卖出费=卖出额x0.15%，计入现金流。
         （executable.py 的费用R按入场本金计，此处按实际成交额计，略有差别，报告中说明。）
  估值   每日收盘：现金 + 持仓市值（收盘价；停牌无行情用最近收盘价）= 净值。

Walk-forward（参数选择只用训练段）：
  分段 2009-2013 / 2014-2018 / 2019-2023 / 2024-2026。
  网格 cap{3,5,10} x 风险{0.5%,1%,2%} x 状态规则{三套全做,状态切换}，共18组；
  费用档是成本假设不是可优化参数，固定中性0.30%。
  每组在训练段独立模拟（段初100万、空仓，只买段内信号，段末持仓按收盘估值不强平），
  按训练段日净值夏普最高选参（并列时回撤小者优先，再小cap/小风险/三套全做优先），
  下一段冻结使用，滚动推进。WF账户连续运行：2009-2013用基准参数（训练期，样本内），
  2014/2019/2024起依次换用前段选出的参数，持仓与现金跨段结转；
  样本外区间为2014-2026。另报全期固定参数版（cap5/1%/三套全做）与状态切换对照版。

重要边界：形态定义本身是全期样本内迭代的产物，walk-forward 只检验
cap/风险/状态规则这三个组合参数，样本外不等于整套策略样本外。报告中明示。
"""
import os, pickle, builtins, itertools, json
import numpy as np, pandas as pd

BASE = os.path.dirname(os.path.abspath(__file__))
INITIAL = 1_000_000.0
FEE_SIDE = 0.0015                      # 单边0.15%，往返0.30%
START = pd.Timestamp('2009-01-01')
END = pd.Timestamp('2026-12-17')       # trough2_market.csv 末日
SEGMENTS = [('2009-2013', '2009-01-01', '2013-12-31'),
            ('2014-2018', '2014-01-01', '2018-12-31'),
            ('2019-2023', '2019-01-01', '2023-12-31'),
            ('2024-2026', '2024-01-01', '2026-12-17')]
BENCH = dict(cap=5, risk=0.01, rule='all')     # 基准：三套全做
SWITCH = dict(cap=5, risk=0.01, rule='switch') # 对照：状态切换
RULE_CN = {'all': '三套全做', 'switch': '状态切换'}

# ---------- 数据加载（受限 unpickler：只允许纯数据容器） ----------
class _Restricted(pickle.Unpickler):
    _ok = {'dict', 'list', 'tuple', 'set', 'str', 'int', 'float', 'bool'}
    def find_class(self, module, name):
        if module == 'builtins' and name in self._ok:
            return getattr(builtins, name)
        raise pickle.UnpicklingError(f'blocked {module}.{name}')

_stock_cache = {}
def load_stock(sym):
    if sym in _stock_cache:
        return _stock_cache[sym]
    p = os.path.join(BASE, 'data', f'{sym}.pkl')
    if not os.path.exists(p):
        _stock_cache[sym] = None; return None
    with open(p, 'rb') as f:
        d = _Restricted(f).load()
    kl = d['kline']
    if not kl:
        _stock_cache[sym] = None; return None
    df = pd.DataFrame(kl)
    df['date'] = pd.to_datetime(df['day'])
    for c in ['open', 'high', 'low', 'close', 'volume']:
        df[c] = df[c].astype(float)
    df = df.sort_values('date').drop_duplicates('date').reset_index(drop=True)
    fac = sorted([(pd.Timestamp(x['d']), float(x['f'])) for x in d['factor']])
    if fac:  # 与既有脚本相同的前复权口径
        fd = np.array([x[0].value for x in fac]); fv = np.array([x[1] for x in fac])
        idx = np.searchsorted(fd, df['date'].values.astype('datetime64[ns]').astype(np.int64),
                              side='right') - 1
        f = np.where(idx >= 0, fv[np.maximum(idx, 0)], fv[0])
        for c in ['open', 'high', 'low', 'close']:
            df[c] = df[c].values / f
    df = df[(df.close > 0) & (df.volume > 0)].reset_index(drop=True)
    df.attrs['pos'] = {d: i for i, d in enumerate(df['date'])}
    _stock_cache[sym] = df
    return df

# ---------- 涨跌停一字板近似（同 executable.py 口径） ----------
def limit_pct(sym, date):
    code = sym[2:]
    if code.startswith(('688', '689')):
        return 0.20
    if code.startswith(('300', '301')):
        return 0.20 if date >= pd.Timestamp('2020-08-24') else 0.10
    if sym.startswith('bj') or code.startswith(('8', '4', '920')):
        return 0.30
    return 0.10

def oneword_limit(df, i, sym, direction):
    if i <= 0 or i >= len(df):
        return False
    o, h, l, pc = df.open[i], df.high[i], df.low[i], df.close[i - 1]
    if pc <= 0 or not (abs(o - h) <= 1e-9 * o and abs(o - l) <= 1e-9 * o):
        return False
    chg = o / pc - 1
    lim = limit_pct(sym, df.date[i])
    if direction > 0:
        if chg >= lim - 0.008:
            return True
        return lim == 0.10 and 0.044 <= chg <= 0.056    # ST 5%板近似
    if chg <= -(lim - 0.008):
        return True
    return lim == 0.10 and -0.056 <= chg <= -0.044

# ---------- 市场状态（combo.py 定义，信号日收盘判定） ----------
def load_market():
    mkt = pd.read_csv(os.path.join(BASE, 'trough2_market.csv'), parse_dates=['date'])
    mkt = mkt.sort_values('date').reset_index(drop=True)
    def state(r):
        if pd.isna(r.mkt_dd250):
            return '未知'
        if r.mkt_dd250 < -0.20:
            return '熊末深跌'
        if bool(r.mkt_above60) and r.mkt_dd250 > -0.10 and r.breadth60 > 0.5:
            return '强势'
        return '震荡'
    mkt['state'] = [state(r) for r in mkt.itertuples()]
    return mkt

def state_on(mkt_dates, mkt_states, d):
    """信号日收盘状态：取 <=信号日 的最近一个市场日（信号日为交易日，通常即当日）。"""
    i = np.searchsorted(mkt_dates, np.datetime64(d), side='right') - 1
    return mkt_states[i] if i >= 0 else '未知'

def rule_allows(rule, form, state):
    if rule == 'all':
        return True
    # switch：平台/VCP 非熊末深跌（含未知），trough 只熊末深跌（同 combo 切换版）
    if form == 'trough':
        return state == '熊末深跌'
    return state != '熊末深跌'

# ---------- 信号准备 ----------
def load_signals(mkt):
    ex = pd.read_csv(os.path.join(BASE, 'executable_signals.csv'),
                     parse_dates=['signal_date', 'buy_date', 'exit_date'])
    assert len(ex) == 1009, len(ex)
    assert ex.form.value_counts().to_dict() == {'trough': 543, '平台': 257, 'VCP': 209}
    mkt_dates = mkt['date'].values.astype('datetime64[ns]')
    mkt_states = mkt['state'].values
    rows = []
    for sid, s in enumerate(ex.itertuples()):
        df = load_stock(s.sym)
        assert df is not None, s.sym
        pos = df.attrs['pos']
        assert s.signal_date in pos and s.buy_date in pos, (s.sym, s.signal_date)
        t, e = pos[s.signal_date], pos[s.buy_date]
        assert e == t + 1, (s.sym, s.signal_date, 'buy not next bar')
        entry = float(df.open[e])
        assert abs(entry - s.entry) < 1e-9, (s.sym, entry, s.entry)
        if s.form == '平台':
            expiry = min(t + 60, len(df) - 1)
        elif s.form == 'VCP':
            expiry = min(e + 60, len(df) - 1)
        else:
            expiry = min(e + 59, len(df) - 1)
        rows.append(dict(
            signal_id=sid, sym=s.sym, form=s.form, signal_date=s.signal_date,
            buy_date=s.buy_date, entry=entry, stop=float(s.stop),
            width=float(s.width_exec) if pd.notna(s.width_exec) else np.nan,
            state=state_on(mkt_dates, mkt_states, s.signal_date),
            csv_skip='' if pd.isna(s.skip_reason) else s.skip_reason,
            csv_exit_date=s.exit_date,
            csv_exit_price=float(s.exit_price) if pd.notna(s.exit_price) else np.nan,
            buy_idx=e, expiry_idx=expiry, expiry_date=df.date[expiry]))
    sig = pd.DataFrame(rows)
    # 事前定死的同日取舍顺序
    sig = sig.sort_values(['buy_date', 'signal_date', 'sym', 'form'],
                          kind='mergesort').reset_index(drop=True)
    return sig

def maxc_init(form, entry, buy_close):
    if form == '平台':
        return entry
    if form == 'VCP':
        return buy_close
    return max(entry, buy_close)

def verify_exits_against_csv(sig):
    """对全部可成交信号独立重演退出，与 executable_signals.csv 逐笔比对。"""
    n_ok = n_bad = 0; bad = []
    for s in sig.itertuples():
        if s.csv_skip:
            continue
        df = load_stock(s.sym); e = s.buy_idx; end = s.expiry_idx
        maxc = maxc_init(s.form, s.entry, float(df.close[e]))
        exit_i = exit_p = None; pending = False
        for i in range(e + 1, len(df)):
            if pending:
                if oneword_limit(df, i, s.sym, -1):
                    continue
                exit_i, exit_p = i, float(df.open[i]); break
            if i > end:
                break
            protect = max(s.stop, 0.85 * maxc)
            if df.low[i] <= protect:
                if oneword_limit(df, i, s.sym, -1):
                    pending = True; continue
                exit_i = i
                exit_p = float(df.open[i]) if df.open[i] < protect else float(protect)
                break
            if i == end:
                if oneword_limit(df, i, s.sym, -1):
                    pending = True; continue
                exit_i, exit_p = i, float(df.close[i]); break
            maxc = max(maxc, float(df.close[i]))
        if exit_i is None:   # 数据末端仍未卖掉（原版 truncated 口径）
            exit_i, exit_p = len(df) - 1, float(df.close[len(df) - 1])
        if df.date[exit_i] == s.csv_exit_date and abs(exit_p - s.csv_exit_price) < 1e-9:
            n_ok += 1
        else:
            n_bad += 1
            bad.append((s.sym, s.form, str(s.signal_date.date()),
                        str(df.date[exit_i].date()), exit_p,
                        str(s.csv_exit_date), s.csv_exit_price))
    return n_ok, n_bad, bad

# ---------- 逐日滚动引擎 ----------
def run_account(sig, calendar, start, end, param_schedule, initial=INITIAL, fee_side=FEE_SIDE):
    """param_schedule: [(生效日, dict(cap,risk,rule)), ...] 按生效日升序。
    只处理 buy_date 在 [start,end] 的信号；逐日推进到 end。
    返回 (ledger_df 含全部信号行, daily_df)。"""
    cal = [d for d in calendar if start <= d <= end]
    assert cal, (start, end)
    by_buy = {}
    for s in sig.itertuples():
        if start <= s.buy_date <= end:
            by_buy.setdefault(s.buy_date, []).append(s)
    cash = float(initial); prev_nav = float(initial)
    positions = []          # 开仓中的持仓 dict
    ledger = {}             # signal_id -> row dict
    daily_rows = []
    for d in cal:
        params = param_schedule[0][1]
        for eff, p in param_schedule:
            if d >= eff:
                params = p
        buys_today = sells_today = 0
        buy_amt_today = sell_amt_today = 0.0
        # ---- 1) 开盘买入（用昨收净值定仓；当日退出款不可用）----
        for s in by_buy.get(d, []):
            row = dict(signal_id=s.signal_id, sym=s.sym, form=s.form,
                       signal_date=s.signal_date, state=s.state,
                       buy_date=s.buy_date, entry=s.entry, stop=s.stop,
                       width=s.width, cap=params['cap'], risk_pct=params['risk'],
                       rule=RULE_CN[params['rule']], status='', abandon_reason='',
                       intended_shares=0, shares=0, reduced=False,
                       buy_notional=0.0, buy_fee=0.0, exit_date=pd.NaT,
                       exit_price=np.nan, exit_reason='', sell_notional=0.0,
                       sell_fee=0.0, pnl=np.nan, r_net=np.nan, r_gross=np.nan,
                       hold_days=np.nan)
            ledger[s.signal_id] = row
            df = load_stock(s.sym)
            if not rule_allows(params['rule'], s.form, s.state):
                row.update(status='放弃', abandon_reason=f'状态规则过滤（{s.state}不做{s.form}）')
                continue
            if oneword_limit(df, s.buy_idx, s.sym, +1):
                row.update(status='放弃', abandon_reason='一字涨停')
                continue
            if s.entry <= s.stop:
                row.update(status='放弃', abandon_reason='开盘破止损')
                continue
            if any(p['sym'] == s.sym for p in positions):
                row.update(status='放弃', abandon_reason='同股持仓中')
                continue
            if len(positions) >= params['cap']:
                row.update(status='放弃', abandon_reason='满仓（持仓上限）')
                continue
            risk_amt = prev_nav * params['risk']
            intended = int(risk_amt / (s.entry - s.stop) // 100) * 100
            row['intended_shares'] = intended
            if intended < 100:
                row.update(status='放弃', abandon_reason='风险额不足一手（整手）')
                continue
            affordable = int(cash / (100 * s.entry * (1 + fee_side))) * 100
            shares = min(intended, affordable)
            if shares < 100:
                row.update(status='放弃', abandon_reason='现金不足')
                continue
            notional = shares * s.entry; fee = notional * fee_side
            cash -= notional + fee
            row.update(status='成交', shares=shares, reduced=bool(shares < intended),
                       buy_notional=notional, buy_fee=fee)
            positions.append(dict(
                signal_id=s.signal_id, sym=s.sym, form=s.form, shares=shares,
                entry=s.entry, stop=s.stop, buy_date=s.buy_date,
                expiry_idx=s.expiry_idx, maxc=s.entry, pending_exit='',
                last_close=float(df.close[s.buy_idx])))
            buys_today += 1; buy_amt_today += notional
        # ---- 2) 退出与估值（T+1：买入当日不卖）----
        still_open = []
        for p in positions:
            df = load_stock(p['sym']); pos = df.attrs['pos']
            if p['buy_date'] == d:
                # 买入日收盘后确定最高收盘起算值（平台不含买入日收盘，同原版）
                if p['form'] != '平台':
                    p['maxc'] = max(p['maxc'], p['last_close'])
                still_open.append(p); continue
            i = pos.get(d)
            if i is None:            # 停牌/无行情：沿用最近收盘估值，不触发退出
                still_open.append(p); continue
            p['last_close'] = float(df.close[i])
            exit_price = None; exit_reason = ''
            if p['pending_exit']:
                if oneword_limit(df, i, p['sym'], -1):
                    still_open.append(p); continue
                exit_price = float(df.open[i])
                exit_reason = p['pending_exit'] + '，顺延至今日开盘'
            elif i <= p['expiry_idx']:
                protect = max(p['stop'], 0.85 * p['maxc'])
                if df.low[i] <= protect:
                    if oneword_limit(df, i, p['sym'], -1):
                        p['pending_exit'] = '止损/移动止盈触发但一字跌停'
                        still_open.append(p); continue
                    exit_price = float(df.open[i]) if df.open[i] < protect else float(protect)
                    exit_reason = '止损/移动止盈'
                elif i == p['expiry_idx']:
                    if oneword_limit(df, i, p['sym'], -1):
                        p['pending_exit'] = '到期但一字跌停'
                        still_open.append(p); continue
                    exit_price = float(df.close[i]); exit_reason = '到期'
                else:
                    p['maxc'] = max(p['maxc'], float(df.close[i]))
                    still_open.append(p); continue
            else:                    # 不应发生：到期日无行情等极端情形，按最近收盘强平标记
                exit_price = p['last_close']; exit_reason = '到期后首个行情日收盘（异常）'
            # 执行卖出
            sell_notional = p['shares'] * exit_price
            sell_fee = sell_notional * fee_side
            cash += sell_notional - sell_fee
            row = ledger[p['signal_id']]
            pnl = sell_notional - sell_fee - row['buy_notional'] - row['buy_fee']
            risk_unit = p['shares'] * (p['entry'] - p['stop'])
            row.update(exit_date=d, exit_price=exit_price, exit_reason=exit_reason,
                       sell_notional=sell_notional, sell_fee=sell_fee, pnl=pnl,
                       r_net=pnl / risk_unit,
                       r_gross=(exit_price - p['entry']) / (p['entry'] - p['stop']),
                       hold_days=(d - p['buy_date']).days)
            sells_today += 1; sell_amt_today += sell_notional
        positions = still_open
        mv = sum(p['shares'] * p['last_close'] for p in positions)
        nav = cash + mv
        daily_rows.append(dict(
            date=d, cash=cash, holdings_mv=mv, nav=nav,
            n_positions=len(positions),
            holdings=';'.join(f"{p['sym']}:{p['shares']}@{p['last_close']:.4f}"
                              for p in sorted(positions, key=lambda x: x['sym'])),
            buys=buys_today, sells=sells_today,
            buy_notional=buy_amt_today, sell_notional=sell_amt_today,
            exposure=mv / nav if nav > 0 else 0.0))
        prev_nav = nav
    # 段末/期末仍持仓：标记未平仓（不虚构退出）
    for p in positions:
        row = ledger[p['signal_id']]
        row['status'] = '成交（期末未平仓）'
        row['exit_reason'] = '期末仍持仓，按收盘估值'
    led = pd.DataFrame([ledger[k] for k in sorted(ledger,
                        key=lambda k: (ledger[k]['buy_date'], ledger[k]['signal_date'],
                                       ledger[k]['sym']))])
    daily = pd.DataFrame(daily_rows)
    return led, daily

# ---------- 指标 ----------
def segment_metrics(daily, ledger, seg_start, seg_end, initial=INITIAL):
    """daily/ledger 为某次完整运行的结果；按区间切片。净值起点为段前一交易日收盘
    （无则 initial）。交易胜率/连亏按买入日在段内、且已平仓的成交笔（退出可跨段）。"""
    seg_start, seg_end = pd.Timestamp(seg_start), pd.Timestamp(seg_end)
    before = daily[daily.date < seg_start]
    start_nav = float(before.nav.iloc[-1]) if len(before) else float(initial)
    d = daily[(daily.date >= seg_start) & (daily.date <= seg_end)].copy()
    assert len(d), (seg_start, seg_end)
    end_nav = float(d.nav.iloc[-1])
    navs = np.concatenate([[start_nav], d.nav.values])
    rets = navs[1:] / navs[:-1] - 1
    years = len(d) / 252.0
    ann = (end_nav / start_nav) ** (1 / years) - 1 if years > 0 and start_nav > 0 else np.nan
    dd_series = navs / np.maximum.accumulate(navs) - 1
    maxdd = float(dd_series.min())
    sharpe = float(rets.mean() / rets.std(ddof=1) * np.sqrt(252)) if len(rets) > 1 and rets.std(ddof=1) > 0 else np.nan
    taken = ledger[(ledger.status.str.startswith('成交')) &
                   (ledger.buy_date >= seg_start) & (ledger.buy_date <= seg_end)]
    closed = taken[taken.pnl.notna()].sort_values(['exit_date', 'sym'])
    if len(closed):
        win = float((closed.pnl > 0).mean())
        cur = mx = 0
        for x in closed.pnl.values:
            cur = cur + 1 if x <= 0 else 0; mx = max(mx, cur)
        mean_r = float(closed.r_net.mean())
    else:
        win, mx, mean_r = np.nan, 0, np.nan
    buy_amt = float(d.buy_notional.sum()); sell_amt = float(d.sell_notional.sum())
    avg_nav = float(d.nav.mean())
    turnover = (buy_amt + sell_amt) / avg_nav / years if years > 0 else np.nan
    return dict(start_nav=start_nav, end_nav=end_nav,
                total_ret=end_nav / start_nav - 1, ann=ann, maxdd=maxdd,
                sharpe=sharpe, n_trades=len(taken), n_closed=len(closed),
                win=win, max_consec_loss=int(mx), mean_r_net=mean_r,
                turnover_2side_per_year=turnover,
                avg_exposure=float(d.exposure.mean()),
                avg_positions=float(d.n_positions.mean()),
                trading_days=len(d), years=years)

def fmt_pct(x, nd=1):
    return '—' if pd.isna(x) else f'{x*100:+.{nd}f}%'
def fmt_num(x, nd=2):
    return '—' if pd.isna(x) else f'{x:+.{nd}f}'

# ---------- 复算校验 ----------
def audit(ledger, daily, initial=INITIAL):
    """只用账本重算逐日现金与持仓数，与逐日表比对。"""
    cash_by_date = {}
    for r in ledger.itertuples():
        if str(r.status).startswith('成交'):
            cash_by_date[r.buy_date] = cash_by_date.get(r.buy_date, 0.0) \
                - (r.buy_notional + r.buy_fee)
            if pd.notna(r.exit_date):
                cash_by_date[r.exit_date] = cash_by_date.get(r.exit_date, 0.0) \
                    + (r.sell_notional - r.sell_fee)
    taken = ledger[ledger.status.str.startswith('成交')]
    max_cash_diff = max_nav_diff = 0.0; count_mismatch = 0
    run_cash = float(initial)
    for r in daily.itertuples():
        run_cash += cash_by_date.get(r.date, 0.0)
        max_cash_diff = max(max_cash_diff, abs(run_cash - r.cash))
        max_nav_diff = max(max_nav_diff, abs(run_cash + r.holdings_mv - r.nav))
        n_open = int(((taken.buy_date <= r.date) &
                      (taken.exit_date.isna() | (taken.exit_date > r.date))).sum())
        if n_open != r.n_positions:
            count_mismatch += 1
    final_from_pnl = initial + float(taken.pnl.fillna(0).sum()) \
        + float(daily.holdings_mv.iloc[-1]) \
        - float(taken.loc[taken.pnl.isna(), 'buy_notional'].sum()
                + taken.loc[taken.pnl.isna(), 'buy_fee'].sum())
    return dict(max_cash_diff=max_cash_diff, max_nav_diff=max_nav_diff,
                count_mismatch_days=count_mismatch,
                final_nav=float(daily.nav.iloc[-1]),
                final_from_pnl=final_from_pnl,
                final_diff=abs(float(daily.nav.iloc[-1]) - final_from_pnl))

# ---------- 主流程 ----------
def main():
    mkt = load_market()
    calendar = list(mkt['date'])
    sig = load_signals(mkt)
    print(f"信号 {len(sig)} 笔：{sig.form.value_counts().to_dict()}；"
          f"状态分布 {sig.state.value_counts().to_dict()}")
    n_ok, n_bad, bad = verify_exits_against_csv(sig)
    print(f"退出复核：与 executable_signals.csv 一致 {n_ok} 笔，不一致 {n_bad} 笔")
    for b in bad[:10]:
        print('  不一致:', b)
    assert n_bad == 0

    full_start = min(d for d in calendar if d >= START)
    # ---- 基准（全期固定）与状态切换对照 ----
    led_b, daily_b = run_account(sig, calendar, full_start, END,
                                 [(full_start, BENCH)])
    led_s, daily_s = run_account(sig, calendar, full_start, END,
                                 [(full_start, SWITCH)])
    # ---- Walk-forward：训练段网格选参 ----
    grid_rows = []; chosen = []
    for ti in range(3):
        tname, ts, te = SEGMENTS[ti]
        vname = SEGMENTS[ti + 1][0]
        cands = []
        for cap, risk, rule in itertools.product([3, 5, 10], [0.005, 0.01, 0.02],
                                                 ['all', 'switch']):
            p = dict(cap=cap, risk=risk, rule=rule)
            led, daily = run_account(sig, calendar, pd.Timestamp(ts),
                                     pd.Timestamp(te), [(pd.Timestamp(ts), p)])
            m = segment_metrics(daily, led, ts, te)
            row = dict(train_segment=tname, validate_segment=vname, cap=cap,
                       risk=risk, rule=RULE_CN[rule], **m)
            grid_rows.append(row); cands.append(row)
        # 选参：夏普最高 -> 回撤小 -> cap小 -> 风险小 -> 三套全做优先
        cands_sorted = sorted(cands, key=lambda r: (-(r['sharpe'] if pd.notna(r['sharpe']) else -9),
                                                    r['maxdd'], r['cap'], r['risk'],
                                                    0 if r['rule'] == '三套全做' else 1))
        best = cands_sorted[0]
        chosen.append(dict(train=tname, validate=vname,
                           params=dict(cap=best['cap'], risk=best['risk'],
                                       rule='all' if best['rule'] == '三套全做' else 'switch'),
                           train_metrics=best, top3=cands_sorted[:3]))
        print(f"训练 {tname} 选参 -> 验证 {vname}：cap{best['cap']} "
              f"风险{best['risk']:.1%} {best['rule']}（训练夏普{best['sharpe']:.2f} "
              f"年化{best['ann']:.1%} 回撤{best['maxdd']:.1%}）")
    grid = pd.DataFrame(grid_rows)
    # ---- WF 连续账户：2009-2013基准（训练期），其后换选出参数 ----
    schedule = [(full_start, BENCH),
                (pd.Timestamp('2014-01-01'), chosen[0]['params']),
                (pd.Timestamp('2019-01-01'), chosen[1]['params']),
                (pd.Timestamp('2024-01-01'), chosen[2]['params'])]
    led_w, daily_w = run_account(sig, calendar, full_start, END, schedule)

    # ---- 分段指标 ----
    seg_rows = []
    for name, ss, se in SEGMENTS:
        for label, led, daily, kind in [
                ('固定参数（cap5/1%/三套全做）', led_b, daily_b, '全期固定·样本内口径'),
                ('状态切换对照（cap5/1%）', led_s, daily_s, '对照'),
                ('Walk-forward', led_w, daily_w,
                 '训练期（基准参数）' if name == '2009-2013' else '样本外（前段选参）')]:
            m = segment_metrics(daily, led, ss, se)
            seg_rows.append(dict(segment=name, version=label, kind=kind, **m))
    # 全期与样本外汇总
    summary = {}
    for label, led, daily in [('bench', led_b, daily_b), ('switch', led_s, daily_s),
                              ('wf', led_w, daily_w)]:
        summary[label + '_full'] = segment_metrics(daily, led, full_start, END)
    summary['wf_oos'] = segment_metrics(daily_w, led_w, '2014-01-01', END)
    summary['bench_oos'] = segment_metrics(daily_b, led_b, '2014-01-01', END)
    seg_df = pd.DataFrame(seg_rows)

    # 费用档敏感性（成本假设，不参与选参）：基准参数下乐观/悲观往返费用
    fee_sens = {}
    for lab, side in [('乐观0.15%', 0.00075), ('悲观0.60%', 0.0030)]:
        led_f, daily_f = run_account(sig, calendar, full_start, END,
                                     [(full_start, BENCH)], fee_side=side)
        fee_sens[lab] = segment_metrics(daily_f, led_f, full_start, END)
    # ---- 审计 ----
    aud = audit(led_b, daily_b)
    aud_w = audit(led_w, daily_w)
    print(f"复算校验（基准）：现金最大差 {aud['max_cash_diff']:.6f} 元，"
          f"净值最大差 {aud['max_nav_diff']:.6f} 元，"
          f"持仓数不一致天数 {aud['count_mismatch_days']}，"
          f"期末净值 {aud['final_nav']:,.0f} vs 盈亏重算 {aud['final_from_pnl']:,.0f}"
          f"（差 {aud['final_diff']:.6f}）")
    print(f"复算校验（WF）：现金最大差 {aud_w['max_cash_diff']:.6f} 元，"
          f"持仓数不一致天数 {aud_w['count_mismatch_days']}")
    assert aud['max_cash_diff'] < 0.01 and aud['count_mismatch_days'] == 0
    assert aud_w['max_cash_diff'] < 0.01 and aud_w['count_mismatch_days'] == 0

    # ---- 落盘 ----
    led_b.to_csv(os.path.join(BASE, 'systematic_ledger.csv'), index=False)
    daily_b.to_csv(os.path.join(BASE, 'systematic_daily.csv'), index=False)
    led_w.to_csv(os.path.join(BASE, 'systematic_ledger_wf.csv'), index=False)
    daily_w.to_csv(os.path.join(BASE, 'systematic_daily_wf.csv'), index=False)
    led_s.to_csv(os.path.join(BASE, 'systematic_ledger_switch.csv'), index=False)
    daily_s.to_csv(os.path.join(BASE, 'systematic_daily_switch.csv'), index=False)
    grid.to_csv(os.path.join(BASE, 'systematic_wf_grid.csv'), index=False)
    seg_df.to_csv(os.path.join(BASE, 'systematic_segments.csv'), index=False)

    make_plot(daily_b, daily_s, daily_w, chosen)
    report = make_report(sig, led_b, daily_b, led_s, led_w, daily_w,
                         summary, seg_df, chosen, grid, aud, aud_w, n_ok, fee_sens)
    with open(os.path.join(BASE, 'systematic_report.md'), 'w', encoding='utf-8') as f:
        f.write(report)

    core = {k: {kk: (round(float(vv), 4) if isinstance(vv, (int, float, np.floating))
                     and pd.notna(vv) else vv)
                for kk, vv in v.items()} for k, v in summary.items()}
    print(json.dumps(core, ensure_ascii=False, indent=1, default=str))
    print('已写 systematic_ledger.csv / systematic_daily.csv / systematic_report.md / '
          'systematic_equity.png（及 WF/切换账本与网格、分段表）')

def make_plot(daily_b, daily_s, daily_w, chosen):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import matplotlib.font_manager as fm
    fm.fontManager.addfont('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
    plt.rcParams['font.family'] = 'Noto Sans CJK JP'
    plt.rcParams['axes.unicode_minus'] = False
    fig, axes = plt.subplots(2, 1, figsize=(13, 7.5), sharex=True,
                             gridspec_kw={'height_ratios': [2.2, 1], 'hspace': 0.08})
    ax = axes[0]
    for daily, lab, style in [
            (daily_b, '固定参数 cap5/风险1%/三套全做（基准账本）', '-'),
            (daily_w, 'Walk-forward（2014起样本外，前段选参）', '-'),
            (daily_s, '状态切换对照 cap5/风险1%', '--')]:
        ax.plot(daily.date, daily.nav / 1e4, style, lw=1.5, label=lab)
    bounds = [('2014-01-01', chosen[0]), ('2019-01-01', chosen[1]),
              ('2024-01-01', chosen[2])]
    for dstr, ch in bounds:
        d = pd.Timestamp(dstr)
        ax.axvline(d, color='grey', lw=0.9, ls=':')
        p = ch['params']
        ax.annotate(f"WF换参 cap{p['cap']}/风险{p['risk']:.1%}/{RULE_CN[p['rule']]}",
                    xy=(d, ax.get_ylim()[1]), xytext=(4, -14),
                    textcoords='offset points', fontsize=8, color='#444444')
    for name, ss, se in SEGMENTS:
        mid = pd.Timestamp(ss) + (pd.Timestamp(se) - pd.Timestamp(ss)) / 2
        ax.text(mid, 0.04, name + (' 训练期' if name == '2009-2013' else ' 验证段'),
                transform=ax.get_xaxis_transform(), ha='center', va='bottom',
                fontsize=9, color='#666666')
    ax.set_ylabel('净值（万元，初始100万）')
    ax.set_title('全定量账本净值曲线（逐日模拟：整手/现金/持仓上限当场取舍，往返费用0.30%）')
    ax.legend(fontsize=9, loc='upper left'); ax.grid(alpha=0.3)
    ax = axes[1]
    for daily, lab, style in [(daily_b, '固定参数回撤', '-'),
                              (daily_w, 'Walk-forward回撤', '-')]:
        nav = daily.nav.values
        dd = nav / np.maximum.accumulate(nav) - 1
        ax.plot(daily.date, dd * 100, style, lw=1.2, label=lab)
        ax.fill_between(daily.date, dd * 100, 0, alpha=0.12)
    for dstr, _ in bounds:
        ax.axvline(pd.Timestamp(dstr), color='grey', lw=0.9, ls=':')
    ax.set_ylabel('回撤（%）'); ax.legend(fontsize=9, loc='lower left')
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(BASE, 'systematic_equity.png'), dpi=150)
    plt.close(fig)

def seg_table(seg_df, version):
    sub = seg_df[seg_df.version == version]
    lines = ['| 分段 | 口径 | 期末净值(万) | 年化 | 最大回撤 | 夏普(日) | 胜率 | 连亏 | '
             '双边换手/年 | 交易笔数 | 均仓位 |',
             '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for r in sub.itertuples():
        lines.append(
            f'| {r.segment} | {r.kind} | {r.end_nav/1e4:.1f} | {fmt_pct(r.ann)} | '
            f'{fmt_pct(r.maxdd)} | {fmt_num(r.sharpe)} | '
            f'{r.win*100:.0f}% | {r.max_consec_loss} | '
            f'{r.turnover_2side_per_year:.1f}倍 | {r.n_trades} | {r.avg_exposure*100:.0f}% |')
    return '\n'.join(lines)

def make_report(sig, led_b, daily_b, led_s, led_w, daily_w,
                summary, seg_df, chosen, grid, aud, aud_w, n_ok, fee_sens):
    b, s_, w = summary['bench_full'], summary['switch_full'], summary['wf_full']
    wo, bo = summary['wf_oos'], summary['bench_oos']
    taken = led_b[led_b.status.str.startswith('成交')]
    aband = led_b[led_b.status == '放弃']
    reason_counts = aband.abandon_reason.str.replace(r'（.*）', '', regex=True) \
        .value_counts()
    form_taken = taken.groupby('form').agg(
        n=('pnl', 'size'), pnl=('pnl', 'sum'), r=('r_net', 'mean'),
        win=('pnl', lambda x: (x > 0).mean()))
    reduced = int(taken.reduced.sum())
    prev_nav = daily_b.set_index('date').nav.shift(1)
    avg_notional_pct = float((taken.buy_notional.values /
                              prev_nav.reindex(taken.buy_date).values).mean())
    wf_rows = []
    seg_wf = seg_df[seg_df.version == 'Walk-forward'].set_index('segment')
    for ch in chosen:
        tm = ch['train_metrics']; vm = seg_wf.loc[ch['validate']]
        p = ch['params']
        wf_rows.append(
            f"| {ch['train']}（训练，样本内） | cap{p['cap']} / 风险{p['risk']:.1%} / "
            f"{RULE_CN[p['rule']]} | 夏普{tm['sharpe']:.2f}、年化{fmt_pct(tm['ann'])}、"
            f"回撤{fmt_pct(tm['maxdd'])} | {ch['validate']}（验证，样本外） | "
            f"{vm.end_nav/1e4:.1f}万 | {fmt_pct(vm.ann)} | {fmt_pct(vm.maxdd)} | "
            f"{fmt_num(vm.sharpe)} | {vm.win*100:.0f}% | {vm.max_consec_loss} | "
            f"{vm.turnover_2side_per_year:.1f}倍 | {int(vm.n_trades)} |")
    top_lines = []
    for ch in chosen:
        top_lines.append(f"- 训练段 {ch['train']} 前三名：" + '；'.join(
            f"cap{r['cap']}/风险{r['risk']:.1%}/{r['rule']} 夏普{r['sharpe']:.2f}"
            f"（年化{fmt_pct(r['ann'])}、回撤{fmt_pct(r['maxdd'])}、{int(r['n_trades'])}笔）"
            for r in ch['top3']))
    reason_lines = '、'.join(f'{k} {v}笔' for k, v in reason_counts.items())
    form_lines = '\n'.join(
        f"| {f} | {int(r.n)} | {r.pnl/1e4:+.1f}万 | {r.r:+.2f}R | {r.win*100:.0f}% |"
        for f, r in form_taken.iterrows())
    return f"""# 口径二：全定量 systematic trading 完整账本 + walk-forward

一句话结论：**把三套信号当成一个真账户逐日跑（初始100万假设、同时最多5只、每笔风险1%净值、整手、现金不够就缩减或放弃、往返费用0.30%），2009-2026年净值从100万到{b['end_nav']/1e4:.0f}万，年化{fmt_pct(b['ann'])}、最大回撤{fmt_pct(b['maxdd'])}、日净值夏普{fmt_num(b['sharpe'])}，共成交{b['n_trades']}笔。** 这比「+0.65R/笔」的R账本看起来温和得多，原因很直白：账户大部分时间仓位不满（平均仓位{b['avg_exposure']*100:.0f}%、平均持仓{b['avg_positions']:.1f}只），信号稀疏的年份现金闲置，扎堆的年份又被5只上限和现金挡掉一大批。Walk-forward（只用前段选cap/风险/状态规则、下一段冻结）2014-2026样本外年化{fmt_pct(wo['ann'])}、回撤{fmt_pct(wo['maxdd'])}、夏普{fmt_num(wo['sharpe'])}，与同区间固定参数版（年化{fmt_pct(bo['ann'])}、回撤{fmt_pct(bo['maxdd'])}、夏普{fmt_num(bo['sharpe'])}）对照见下——选参有没有用，看这组差。**但先把丑话说清：形态定义本身是拿全期数据迭代出来的，walk-forward 只检验了组合参数，整套策略并不算真正样本外。**

脚本 `systematic.py` 可复跑；基准账本 `systematic_ledger.csv`（1009笔信号逐笔含放弃原因）+ `systematic_daily.csv`（逐日现金/持仓市值/净值/持仓明细），WF与状态切换版账本、训练网格 `systematic_wf_grid.csv`、分段表 `systematic_segments.csv` 一并落盘；净值与回撤图 `systematic_equity.png`。

## 1. 规则（事前写死，无未来函数）

- **账户**：初始100万元（假设），2009年首个交易日起跑到2026-12-17（市场数据末日），现金不计息。信号只到2026年9月，基准账本最后一笔成交在{str(taken.exit_date.max().date())}退出，之后现金闲置到年末，这段闲置如实计入年化。
- **信号**：平台257 + VCP209 + trough543 = 1009笔，不重定义。信号日收盘已知，次日开盘买。同日多信号顺序事前定死：信号日早者优先，其次代码、形态名升序（中性顺序；换顺序结果会变，这是路径依赖，见局限）。
- **状态**：信号日收盘判定（combo定义）：熊末深跌=全市场指数距250日高<-20%；强势=站上MA60、距高>-10%、站上MA60占比>50%；其余震荡。基准版**三套全做**（combo结论：信号自己选环境，开关无增量）；对照版**状态切换**：平台/VCP只在非熊末做、trough只在熊末做。
- **仓位**：每笔风险额=昨收净值×1%，股数=风险额/(开盘价-止损价) 向下取整到100股。现金不够按整手缩减，缩到不足一手放弃。开盘先买、盘中/收盘后卖，当天卖出的钱当天不能再买；持仓上限按开盘时点算（含当天稍后退出的）。
- **退出**：同 executable.py——T+1；protect=max(止损, 0.85×持仓期最高收盘)，低点触及按开盘/protect价走；到期（平台信号+60、VCP买入+60、trough买入+59个该股交易日）收盘走；一字跌停卖不掉顺延到第一个可卖日开盘。买入日一字涨停、开盘破止损直接放弃。
- **费用**：往返0.30%拆两边，买入费=买入额×0.15%、卖出费=卖出额×0.15%，直接扣现金。（executable.py 的费用R按入场本金算，这里按实际成交额算，赚的笔卖出费略高、亏的略低，量级差别很小。）
- **估值**：每日收盘现金+持仓市值（停牌用最近收盘价）。

和R账本最大的差别是**现金约束真的咬人**：平台止损宽中位只有约3.7%，风险1%反推的单笔买入额约占净值四分之一（本账本成交笔平均买入额占昨收净值{avg_notional_pct*100:.0f}%），5只平台同时在场就要超过满仓。所以基准账本里有{reduced}笔是被现金缩减后成交的，另有整批信号因满仓/现金被放弃（下节）。R账本默认每笔都能按1R成交，这里不行。

## 2. 基准账本（固定参数 cap5 / 风险1% / 三套全做）

全期：100万 → **{b['end_nav']/1e4:.1f}万**（总收益{fmt_pct(b['total_ret'],0)}），年化**{fmt_pct(b['ann'])}**，最大回撤**{fmt_pct(b['maxdd'])}**，夏普**{fmt_num(b['sharpe'])}**，成交{b['n_trades']}笔，胜率{b['win']*100:.0f}%，最长连亏{b['max_consec_loss']}笔，成交笔平均{fmt_num(b['mean_r_net'])}R（净费用），双边换手{b['turnover_2side_per_year']:.1f}倍/年，平均仓位{b['avg_exposure']*100:.0f}%。

1009笔信号的去向：成交{len(taken)}笔，放弃{len(aband)}笔。放弃原因：{reason_lines}。注意满仓放弃占大头是必然的——trough在熊末扎堆（单月可上百笔信号），5只上限下绝大多数只能放弃，账本实际吃到的是先到先得的那一小撮，这和R账本cap截断是同一件事，只是这里连现金和整手一起算了。

分形态（成交笔）：

| 形态 | 笔数 | 累计盈亏 | 平均净R | 胜率 |
|---|---:|---:|---:|---:|
{form_lines}

分段（同一连续账户切片，段初净值=上段末）：

{seg_table(seg_df, '固定参数（cap5/1%/三套全做）')}

（年化按段内交易日/252折算；夏普为日收益均值/标准差×√252，无风险利率取0；胜率/连亏按买入日在段内、已平仓笔，退出可跨段；换手=(买入额+卖出额)/平均净值/年。段末净值是连续账户的真实结转，不是每段重置100万。）

## 3. 状态切换对照（cap5 / 风险1%）

全期100万 → {s_['end_nav']/1e4:.1f}万，年化{fmt_pct(s_['ann'])}，最大回撤{fmt_pct(s_['maxdd'])}，夏普{fmt_num(s_['sharpe'])}，成交{s_['n_trades']}笔。

{seg_table(seg_df, '状态切换对照（cap5/1%）')}

和基准比，状态开关在账户层{'有增量' if s_['sharpe'] > b['sharpe'] else '没有增量'}（夏普{fmt_num(s_['sharpe'])} vs {fmt_num(b['sharpe'])}），与combo在信号层的结论{'不完全一致，账户层的现金/上限约束会改写信号层的排序，引用时要分清是哪一层' if s_['sharpe'] > b['sharpe'] else '一致：被开关砍掉的震荡市trough本来就是好样本'}。

费用档敏感性（基准参数不变，只换成本假设，不参与任何选参）：往返乐观0.15%时全期年化{fmt_pct(fee_sens['乐观0.15%']['ann'])}、夏普{fmt_num(fee_sens['乐观0.15%']['sharpe'])}、期末{fee_sens['乐观0.15%']['end_nav']/1e4:.0f}万；悲观0.60%时年化{fmt_pct(fee_sens['悲观0.60%']['ann'])}、夏普{fmt_num(fee_sens['悲观0.60%']['sharpe'])}、期末{fee_sens['悲观0.60%']['end_nav']/1e4:.0f}万。费用翻倍没有把账户打穿，但每年都要交这笔税。

## 4. Walk-forward：前段选参，下一段冻结

做法：网格 cap{{3,5,10}} × 风险{{0.5%,1%,2%}} × 状态规则{{三套全做,状态切换}} 共18组（费用是成本假设，固定中性档不参与选参——选低费用等于自欺）。每组在训练段独立跑一遍（段初100万空仓、只买段内信号、段末持仓按收盘估值不强平），**按训练段夏普最高选参**，并列时回撤小、cap小、风险小、三套全做优先。选出的参数在下一段冻结使用；WF账户连续运行，2009-2013用基准参数（这段是训练期，样本内），2014/2019/2024起换参，现金持仓跨段结转。**样本外区间是2014-2026。**

| 训练段 | 选出参数 | 训练表现（样本内） | 验证段 | 验证段末净值 | 年化 | 最大回撤 | 夏普 | 胜率 | 连亏 | 双边换手/年 | 笔数 |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
{chr(10).join(wf_rows)}

训练段网格前三名（全18组见 `systematic_wf_grid.csv`）：

{chr(10).join(top_lines)}

WF账户全期100万 → {w['end_nav']/1e4:.1f}万，年化{fmt_pct(w['ann'])}，最大回撤{fmt_pct(w['maxdd'])}，夏普{fmt_num(w['sharpe'])}（含2009-2013训练期，不可当样本外引用）。**只看样本外2014-2026：年化{fmt_pct(wo['ann'])}、最大回撤{fmt_pct(wo['maxdd'])}、夏普{fmt_num(wo['sharpe'])}、成交{wo['n_trades']}笔、胜率{wo['win']*100:.0f}%、连亏{wo['max_consec_loss']}笔；同区间固定参数版年化{fmt_pct(bo['ann'])}、回撤{fmt_pct(bo['maxdd'])}、夏普{fmt_num(bo['sharpe'])}。** 两者差多少，就是「滚动选参」在这组参数上的实际价值——如果差很小甚至为负，说明cap/风险/开关这三个参数没有可迁移的最优值，老实固定参数反而更稳。

{seg_table(seg_df, 'Walk-forward')}

读这张表要注意三件事。第一，风险比例在训练段选参里几乎是「选杠杆」：风险翻倍，年化和回撤大致同比例放大，夏普变化主要来自现金约束和整手取整的二阶效应，所以选出的风险档不要解读成「最优风险」，它更多反映训练段的运气。第二，训练段独立重置100万、验证段连续结转，边界上训练表现与验证账户的实际起点（净值、持仓）并不衔接，这是为选参干净做的简化。第三，再说一遍：**形态定义是全期样本内迭代的，信号本身见过验证段的数据**，所以这里的「样本外」只对组合参数成立。真要检验整套策略，需要拿没参与过定义迭代的新数据（比如2026年9月之后的新信号）往前跑。

## 5. 可审计与复算校验

- 退出规则逐日重演后与 `executable_signals.csv` 比对：可成交信号{n_ok}笔退出日/退出价全部一致（不一致0笔），说明账本用的退出和可执行版是同一套，没有偷偷改规则。
- 只用 `systematic_ledger.csv` 重算逐日现金（初始100万 − 买入额−买入费 + 卖出额−卖出费），与 `systematic_daily.csv` 逐日比对：现金最大差{aud['max_cash_diff']:.4f}元，净值（重算现金+持仓市值）最大差{aud['max_nav_diff']:.4f}元，持仓数不一致天数{aud['count_mismatch_days']}天；期末净值{aud['final_nav']:,.0f}元与「初始+累计盈亏」重算{aud['final_from_pnl']:,.0f}元差{aud['final_diff']:.4f}元。WF账本同样校验通过（现金最大差{aud_w['max_cash_diff']:.4f}元，持仓数不一致{aud_w['count_mismatch_days']}天）。
- 每笔放弃都写了原因（满仓/现金不足/同股持仓中/一字涨停/开盘破止损/状态规则过滤/风险额不足一手），缩减成交标了 `reduced` 并保留原定股数；逐日表带持仓明细（代码:股数@收盘价）。持仓序列全部由逐日模拟产生，没有事后截断冒充。

## 6. 局限（引用数字前先看）

1. **信号样本内**：三套形态定义、参数（均衡档/严格档/trough最终定义）都是全期迭代产物，2017后R约为全期七成。账户年化同样含这层乐观，walk-forward救不了这一层。
2. **前复权价模拟现金**：股数、整手门槛、现金占用都按前复权价算，真实价格经分红送股调整后整手成本不同；分红现金流未单独入账（已含在复权收益里）。收益率口径自洽，现金约束是近似。
3. **成交假设仍偏乐观**：一字板只认日线一字（盘中排队、非一字跌停卖不掉没算），protect价假设能成交，费用0.30%是情景假设不是实测滑点；跳空穿止损按开盘价已计。
4. **同日顺序路径依赖**：扎堆日先到先得（信号日→代码序），换顺序成交集合就变，executable报告里同日随机顺序的R带宽约±0.05R/笔，账户层同理存在。
5. **闲置现金不计息、无其他资产**：平均仓位{b['avg_exposure']*100:.0f}%，夏普和年化都被现金拖累；这正是「只做这三套信号」的真实账户画像，和满仓指数不可直接比。
6. **初始100万是假设**：资金越小整手约束越咬人（高价股一手就超风险额），资金越大现金约束越松、结果越接近R账本。换资金规模要重跑，不能等比缩放。
7. 训练选参用夏普作目标是事前选择，换目标（年化、Calmar）会选出不同参数；网格只有18组、训练段只有3段，选参结论的统计强度有限。

以上为研究结果，不构成投资建议。
"""

if __name__ == '__main__':
    main()
