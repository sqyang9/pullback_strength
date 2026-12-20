#!/usr/bin/env python3
"""三套形态组合「实盘可执行版」压力测试。

复用已有信号（不重定义形态）：
  平台均衡档 score_balanced.csv (257) / VCP严格固定7.5%止损 vcp_trades.csv (209)
  / trough最终定义 trough2_final_signals.csv (543)，原始日线 data/*.pkl（新浪，前复权口径同原脚本）。

在原模拟之上只加真实摩擦，全部事前定义、无未来函数：
  (a) 平台改为确认日次日开盘买入（止损价=平台顶不变，按新入场价重算宽度；
      次日开盘已跌破止损则放弃）；VCP/trough 原本就是信号次日开盘买入，核实后保持。
  (b) 往返费用三档（佣金+印花+过户+滑点合并，%入场名义本金）：乐观0.15/中性0.30/悲观0.60，
      按 fee_R = fee_pct / width_exec 换算成R扣减（1R=止损宽度占本金比例）。
  (c) 涨跌停不可成交近似（日线OHLC）：买入日一字涨停（开=高=低且涨幅达板）放弃该笔；
      退出触发日/到期日一字跌停则顺延到第一个可卖日按开盘价退出。
      板幅按代码+年份：科创688/689=20%；创业300/301在2020-08-24前10%、后20%；
      北交所30%（本样本无）；其余主板10%。ST状态无历史数据：主板一字且涨跌幅落在
      4.4%~5.6%带内按ST 5%板处理（近似，可能误判/漏判，见报告）。
      涨跌幅用前复权价算（除权日参考价近似），达板容差0.8pp（分价取整）。
  (d) T+1：买入当日不卖。原模拟核实：平台买确认日收盘、次日起退出（合规）；
      VCP次日开盘买、买入日不退出（合规）；trough原模拟含买入当日退出（1笔同日退出），
      可执行版统一改为买入次日起退出。

退出规则保持原样：protect=max(止损, 0.85*持仓期最高收盘)，低点触及按
min(开盘, protect)逻辑（开盘低于protect按开盘、否则按protect）退出；
到期：平台确认日+60、VCP买入日+60、trough买入日+59（同原窗口）收盘退出。
组合层保持原口径：同股持仓期去重、同时持仓上限先到先得截断、固定1R。
"""
import os, pickle, builtins
import numpy as np, pandas as pd

BASE = os.path.dirname(os.path.abspath(__file__))
FEES = {'乐观0.15%': 0.0015, '中性0.30%': 0.0030, '悲观0.60%': 0.0060}

# ---------- 数据加载（受限 unpickler：只允许纯数据容器） ----------
class _Restricted(pickle.Unpickler):
    _ok = {'dict', 'list', 'tuple', 'set', 'str', 'int', 'float', 'bool'}
    def find_class(self, module, name):
        if module == 'builtins' and name in self._ok:
            return getattr(builtins, name)
        raise pickle.UnpicklingError(f'blocked {module}.{name}')

_cache = {}
def load_stock(sym):
    if sym in _cache:
        return _cache[sym]
    p = os.path.join(BASE, 'data', f'{sym}.pkl')
    if not os.path.exists(p):
        _cache[sym] = None; return None
    with open(p, 'rb') as f:
        d = _Restricted(f).load()
    kl = d['kline']
    if not kl:
        _cache[sym] = None; return None
    df = pd.DataFrame(kl)
    df['date'] = pd.to_datetime(df['day'])
    for c in ['open', 'high', 'low', 'close', 'volume']:
        df[c] = df[c].astype(float)
    df = df.sort_values('date').drop_duplicates('date').reset_index(drop=True)
    fac = sorted([(pd.Timestamp(x['d']), float(x['f'])) for x in d['factor']])
    if fac:  # 与原脚本相同的前复权口径
        fd = np.array([x[0].value for x in fac]); fv = np.array([x[1] for x in fac])
        idx = np.searchsorted(fd, df['date'].values.astype('datetime64[ns]').astype(np.int64),
                              side='right') - 1
        f = np.where(idx >= 0, fv[np.maximum(idx, 0)], fv[0])
        for c in ['open', 'high', 'low', 'close']:
            df[c] = df[c].values / f
    df = df[(df.close > 0) & (df.volume > 0)].reset_index(drop=True)
    _cache[sym] = df
    return df

# ---------- 涨跌停一字板近似 ----------
def limit_pct(sym, date):
    code = sym[2:]
    if code.startswith(('688', '689')):
        return 0.20                      # 科创板
    if code.startswith(('300', '301')):
        return 0.20 if date >= pd.Timestamp('2020-08-24') else 0.10   # 创业板改革
    if sym.startswith('bj') or code.startswith(('8', '4', '920')):
        return 0.30                      # 北交所（本样本无此类信号）
    return 0.10                          # 主板

def oneword_limit(df, i, sym, direction):
    """i日是否一字涨停(direction=+1)/一字跌停(-1)。开=高=低 且 涨跌幅达板。"""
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
    else:
        if chg <= -(lim - 0.008):
            return True
        return lim == 0.10 and -0.056 <= chg <= -0.044  # ST 5%板近似

# ---------- 单笔可执行模拟 ----------
def simulate(sym, form, sig_date, stop_abs, width_orig, r_orig, rs_dd60):
    """返回 dict；skip_reason 非空表示放弃该笔。"""
    df = load_stock(sym)
    base = dict(sym=sym, form=form, signal_date=sig_date, r_orig=r_orig,
                width_orig=width_orig, rs_dd60=rs_dd60, skip_reason='')
    if df is None:
        return {**base, 'skip_reason': '无日线数据'}
    pos = df.index[df.date == sig_date]
    if len(pos) == 0:
        return {**base, 'skip_reason': '信号日不在日线中'}
    t = int(pos[0]); e = t + 1                     # 三套统一：信号次日开盘买
    if e >= len(df):
        return {**base, 'skip_reason': '无次日行情'}
    entry = float(df.open[e]); buy_date = df.date[e]
    if form == '平台':
        stop = float(df.close[t] * (1 - width_orig))   # 平台顶，绝对价不变
        maxc = entry
        end = min(t + 60, len(df) - 1)                 # 原窗口：确认日+60
    elif form == 'VCP':
        stop = entry * 0.925                           # 固定7.5%止损（同原版）
        maxc = float(df.close[e])                      # 原版：买入日收盘起算
        end = min(e + 60, len(df) - 1)
    else:  # trough
        stop = float(stop_abs)                         # 信号前20日最低，绝对价不变
        maxc = max(entry, float(df.close[e]))          # 原版买入日收盘参与、但当日不卖(T+1)
        end = min(e + 59, len(df) - 1)                 # 原窗口：买入日+59
    if oneword_limit(df, e, sym, +1):
        return {**base, 'buy_date': buy_date, 'entry': entry, 'stop': stop,
                'skip_reason': '买入日一字涨停'}
    if entry <= stop:
        return {**base, 'buy_date': buy_date, 'entry': entry, 'stop': stop,
                'skip_reason': '开盘已跌破止损'}
    width = (entry - stop) / entry

    def deferred_exit(i):
        """i日一字跌停卖不掉：顺延到第一个非一字跌停日按开盘价卖。"""
        j = i + 1
        while j < len(df) and oneword_limit(df, j, sym, -1):
            j += 1
        if j >= len(df):
            return len(df) - 1, float(df.close[len(df) - 1]), j - i, True
        return j, float(df.open[j]), j - i, False

    exit_i = exit_p = None; deferred = 0; truncated = False; reason = ''
    for i in range(e + 1, end + 1):                    # T+1：买入次日起才可卖
        protect = max(stop, 0.85 * maxc)
        if df.low[i] <= protect:
            if oneword_limit(df, i, sym, -1):
                exit_i, exit_p, deferred, truncated = deferred_exit(i)
                reason = '止损/移动止盈触发但一字跌停顺延'
            else:
                exit_i = i
                exit_p = float(df.open[i]) if df.open[i] < protect else float(protect)
                reason = '止损/移动止盈'
            break
        maxc = max(maxc, float(df.close[i]))
    if exit_i is None:
        if oneword_limit(df, end, sym, -1):
            exit_i, exit_p, deferred, truncated = deferred_exit(end)
            reason = '到期但一字跌停顺延'
        else:
            exit_i, exit_p, reason = end, float(df.close[end]), '到期'
    r_gross = (exit_p - entry) / (entry - stop)
    out = {**base, 'buy_date': buy_date, 'exit_date': df.date[exit_i],
           'entry': entry, 'stop': stop, 'width_exec': width,
           'exit_price': exit_p, 'exit_reason': reason,
           'deferred_days': deferred, 'truncated': truncated,
           'r_gross': r_gross}
    for k, fee in FEES.items():
        out[f'feeR_{k}'] = fee / width
        out[f'r_{k}'] = r_gross - fee / width
    return out

# ---------- 组合层（同 combo.py 口径） ----------
def dedupe(df):
    df = df.sort_values('buy_date')  # 与 combo.py 相同排序，保证原版基线可复现
    kept, open_until = [], {}
    for _, s in df.iterrows():
        if s.sym in open_until and s.buy_date <= open_until[s.sym]:
            continue
        kept.append(s); open_until[s.sym] = s.exit_date
    return pd.DataFrame(kept)

def cap(df, ncap, presorted=False):
    if not presorted:
        df = df.sort_values('buy_date')  # 与 combo.py 相同排序
    kept, exits = [], []
    for _, s in df.iterrows():
        exits = [x for x in exits if x >= s.buy_date]
        if len(exits) >= ncap:
            continue
        kept.append(s); exits.append(s.exit_date)
    return pd.DataFrame(kept)

def stats(df, rcol):
    if len(df) == 0:
        return dict(n=0)
    r = df[rcol].values
    by_exit = df.sort_values('exit_date')[rcol].values  # 同 combo.py 排序口径
    cur = mx = 0
    for x in by_exit:
        cur = cur + 1 if x <= 0 else 0; mx = max(mx, cur)
    cum = np.cumsum(by_exit); dd = float((cum - np.maximum.accumulate(cum)).min())
    yrs = (df.buy_date.max() - df.buy_date.min()).days / 365.25
    late = df[df.buy_date >= '2017-01-01']
    return dict(n=len(df), per_year=round(len(df) / yrs, 1), R=round(float(r.mean()), 3),
                win=round(float((r > 0).mean()), 3), maxloss=mx, maxDD=round(dd, 1),
                totalR=round(float(r.sum()), 1),
                R2017=round(float(late[rcol].mean()), 3) if len(late) else np.nan,
                n2017=len(late))

def show(label, df, rcol):
    s = stats(df, rcol)
    print(f"{label:34s} n={s['n']:4d} {s['per_year']:5.1f}/年 R={s['R']:+.3f} "
          f"胜率{s['win']:.0%} 连亏{s['maxloss']} 回撤{s['maxDD']:.1f}R "
          f"总{s['totalR']:+.1f}R 2017后{s['R2017']:+.3f}({s['n2017']})")
    return s

def main():
    combo = pd.read_csv(os.path.join(BASE, 'combo_signals.csv'),
                        parse_dates=['date', 'buy_date', 'exit_date'])
    rs = {(r.sym, r.form, r.date): r.rs_dd60 for r in combo.itertuples()}

    rows = []
    plat = pd.read_csv(os.path.join(BASE, 'score_balanced.csv'), parse_dates=['date'])
    for s in plat.itertuples():
        rows.append(simulate(s.sym, '平台', s.date, None, s.width, s.r_trail,
                             rs.get((s.sym, '平台', s.date), np.nan)))
    vcp = pd.read_csv(os.path.join(BASE, 'vcp_trades.csv'), parse_dates=['date'])
    vcp = vcp[vcp.group == 'strict_fixed']
    for s in vcp.itertuples():
        rows.append(simulate(s.sym, 'VCP', s.date, None, s.width, s.r,
                             rs.get((s.sym, 'VCP', s.date), np.nan)))
    tr = pd.read_csv(os.path.join(BASE, 'trough2_final_signals.csv'),
                     parse_dates=['date', 'buy_date'])
    for s in tr.itertuples():
        rows.append(simulate(s.sym, 'trough', s.date, s.stop, s.width, s.r_trail,
                             rs.get((s.sym, 'trough', s.date), np.nan)))
    ex = pd.DataFrame(rows)
    ex['buy_date'] = pd.to_datetime(ex['buy_date']); ex['exit_date'] = pd.to_datetime(ex['exit_date'])
    print('信号总数', len(ex), ex.form.value_counts().to_dict())
    skipped = ex[ex.skip_reason != '']
    print('放弃笔数', len(skipped))
    if len(skipped):
        print(skipped.groupby(['form', 'skip_reason']).size().to_string())
        print(skipped[['sym', 'form', 'signal_date', 'buy_date', 'r_orig']].to_string())
    live = ex[ex.skip_reason == ''].copy()
    print('顺延退出笔数', int((live.deferred_days > 0).sum()),
          live[live.deferred_days > 0].groupby('form').size().to_dict(),
          '最长顺延', int(live.deferred_days.max()))
    if (live.deferred_days > 0).any():
        print(live[live.deferred_days > 0][['sym', 'form', 'buy_date', 'exit_date',
              'deferred_days', 'r_orig', 'r_gross']].to_string())

    # 原版基线（combo_signals 原口径复算）
    print('\n== 原版（无摩擦） ==')
    d0 = dedupe(combo)
    orig = {}
    for n in [5, 10]:
        orig[n] = cap(d0, n); show(f'原版 cap{n}', orig[n], 'r')

    # 可执行版
    print('\n== 可执行版 ==')
    d1 = dedupe(live)
    print('去重后', len(d1), d1.form.value_counts().to_dict())
    results = {}
    for n in [5, 10]:
        h = cap(d1, n); results[n] = h
        show(f'可执行 无费用 cap{n}', h, 'r_gross')
        for k in FEES:
            show(f'可执行 {k} cap{n}', h, f'r_{k}')

    # 分形态摩擦（截断前全部可成交信号）
    print('\n== 分形态（全部信号，截断前） ==')
    for f, g in live.groupby('form'):
        print(f"{f}: n={len(g)} 宽度中位{g.width_exec.median():.1%} "
              f"原R={g.r_orig.mean():+.3f} 可执行毛R={g.r_gross.mean():+.3f} "
              f"中性净R={g['r_中性0.30%'].mean():+.3f} 悲观净R={g['r_悲观0.60%'].mean():+.3f} "
              f"中性费用拖累={g['feeR_中性0.30%'].mean():.3f}R/笔 "
              f"2017后毛R={g[g.buy_date>='2017-01-01'].r_gross.mean():+.3f} "
              f"2017后中性={g[g.buy_date>='2017-01-01']['r_中性0.30%'].mean():+.3f}")
    print('\n== 分形态（cap5 中性费用内） ==')
    for f, g in results[5].groupby('form'):
        print(f"{f}: n={len(g)} 原R={g.r_orig.mean():+.3f} 毛R={g.r_gross.mean():+.3f} "
              f"中性净R={g['r_中性0.30%'].mean():+.3f} 悲观净R={g['r_悲观0.60%'].mean():+.3f} "
              f"费用拖累中性={g['feeR_中性0.30%'].mean():.3f}R")

    # 稳健性1：同日扎堆按 RS 排序取舍 vs 先到先得（cap5 中性）
    print('\n== 稳健性：cap截断取舍 ==')
    show('先到先得 cap5 中性', results[5], 'r_中性0.30%')
    rs_sorted = d1.sort_values(['buy_date', 'rs_dd60'], ascending=[True, False],
                               kind='mergesort')
    # cap() 内部按 buy_date 稳定排序，保留同日 RS 顺序
    h_rs = cap(rs_sorted, 5, presorted=True)
    show('同日按RS距高降序 cap5 中性', h_rs, 'r_中性0.30%')
    print('  RS版构成', h_rs.form.value_counts().to_dict(),
          '先到先得构成', results[5].form.value_counts().to_dict())
    # 稳健性2：同日顺序随机打乱 200 次，看先到先得的路径依赖幅度
    rng = np.random.default_rng(42); sims = []
    for _ in range(200):
        sh = d1.copy(); sh['_k'] = rng.random(len(sh))
        sh = sh.sort_values(['buy_date', '_k'], kind='mergesort')
        sims.append(stats(cap(sh, 5, presorted=True), 'r_中性0.30%')['R'])
    sims = np.array(sims)
    print(f"同日随机顺序200次 cap5中性 R/笔: 中位{np.median(sims):+.3f} "
          f"5-95分位[{np.percentile(sims,5):+.3f},{np.percentile(sims,95):+.3f}] "
          f"极值[{sims.min():+.3f},{sims.max():+.3f}]")

    # 明细落盘
    ex_out = ex.sort_values(['buy_date', 'form', 'sym'])
    ex_out.to_csv(os.path.join(BASE, 'executable_signals.csv'), index=False)
    for n in [5, 10]:
        results[n].sort_values('buy_date').to_csv(
            os.path.join(BASE, f'executable_trades_cap{n}.csv'), index=False)
    h_rs.sort_values('buy_date').to_csv(
        os.path.join(BASE, 'executable_trades_cap5_rs.csv'), index=False)

    # 对照图
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import matplotlib.font_manager as fm
    fm.fontManager.addfont('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
    plt.rcParams['font.family'] = 'Noto Sans CJK JP'
    plt.rcParams['axes.unicode_minus'] = False
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), gridspec_kw={'width_ratios': [1.5, 1]})
    ax = axes[0]
    for df_, col, lab, style in [
            (orig[5], 'r', '原版 cap5（无摩擦）', '-'),
            (results[5], 'r_gross', '可执行 cap5 毛R（次日开盘+T+1+涨跌停）', '-'),
            (results[5], 'r_中性0.30%', '可执行 cap5 中性费用0.30%', '-'),
            (results[5], 'r_悲观0.60%', '可执行 cap5 悲观费用0.60%', '--')]:
        h = df_.sort_values('exit_date')
        ax.plot(h.exit_date, h[col].cumsum(), style, lw=1.6,
                label=f"{lab}  {h[col].mean():+.2f}R/笔")
    ax.axhline(0, color='grey', lw=0.8); ax.legend(fontsize=9, loc='upper left')
    ax.set_title('累计R曲线（cap5，按退出日）'); ax.set_ylabel('累计R'); ax.grid(alpha=0.3)
    ax = axes[1]
    forms = ['平台', 'VCP', 'trough']; x = np.arange(3); w = 0.26
    orig_r = [live[live.form == f].r_orig.mean() for f in forms]
    gross_r = [live[live.form == f].r_gross.mean() for f in forms]
    net_r = [live[live.form == f]['r_中性0.30%'].mean() for f in forms]
    for vals, off, lab in [(orig_r, -w, '原版'), (gross_r, 0, '可执行毛R'),
                           (net_r, w, '中性费用净R')]:
        bars = ax.bar(x + off, vals, w, label=lab)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.02, f'{v:+.2f}',
                    ha='center', fontsize=9)
    ax.set_xticks(x); ax.set_xticklabels(
        [f"{f}\n宽度中位{live[live.form==f].width_exec.median():.1%}" for f in forms])
    ax.set_title('分形态 R/笔（全部信号，截断前）'); ax.set_ylabel('R/笔')
    ax.axhline(0, color='grey', lw=0.8); ax.legend(fontsize=9); ax.grid(axis='y', alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(BASE, 'executable_compare.png'), dpi=150)
    print('\n已写 executable_signals.csv / executable_trades_cap5.csv / '
          'executable_trades_cap10.csv / executable_trades_cap5_rs.csv / executable_compare.png')

if __name__ == '__main__':
    main()
