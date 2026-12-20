import os, json, pickle, random, time
import numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import matplotlib.font_manager as fm

fm.fontManager.addfont('/usr/share/fonts/opentype/noto/NotoSerifCJK-Regular.ttc')
plt.rcParams['font.family'] = fm.FontProperties(
    fname='/usr/share/fonts/opentype/noto/NotoSerifCJK-Regular.ttc').get_name()
plt.rcParams['axes.unicode_minus'] = False

BASE = os.path.expanduser('~/workspace/pullback-replication')
OUT = os.path.join(BASE, 'quiz', 'blind')
os.makedirs(OUT, exist_ok=True)

seed = int(time.time()) % 100000
rng = random.Random(seed)

d = pd.read_csv(os.path.join(BASE, 'signal_reference_v2_detail.csv'))
d = d[d.date >= '2017-01-01'].copy()          # 2017年后优先
# 混合抽样: 平台4 / VCP3 / trough3
picks = []
for form, n in [('平台均衡', 4), ('VCP严格', 3), ('trough长底部', 3)]:
    pool = d[d.form == form]
    picks.append(pool.sample(n=n, random_state=rng.randrange(10**6)))
sel = pd.concat(picks).sample(frac=1, random_state=rng.randrange(10**6)).reset_index(drop=True)

names = {}
try:
    for r in json.load(open(os.path.join(BASE, 'data', '_list.json'))):
        names[r['symbol']] = r['name']
except Exception:
    pass

def load_qfq(sym):
    with open(os.path.join(BASE, 'data', sym + '.pkl'), 'rb') as fh:
        dd = pickle.load(fh)
    raw, factor = dd['kline'], dd['factor']
    df = pd.DataFrame(raw)
    df['date'] = pd.to_datetime(df['day'])
    for c in ['open', 'high', 'low', 'close', 'volume']:
        df[c] = df[c].astype(float)
    df = df.sort_values('date').drop_duplicates('date').reset_index(drop=True)
    fac = sorted([(pd.Timestamp(x['d']), float(x['f'])) for x in factor])
    if fac:
        fd = np.array([x[0].value for x in fac]); fv = np.array([x[1] for x in fac])
        idx = np.searchsorted(fd, df['date'].values.astype('datetime64[ns]').astype(np.int64),
                              side='right') - 1
        f = np.where(idx >= 0, fv[np.maximum(idx, 0)], fv[0])
        for c in ['open', 'high', 'low', 'close']:
            df[c] = df[c].values / f
    return df[(df.close > 0) & (df.volume > 0)].reset_index(drop=True)

answers = []
for i, row in sel.iterrows():
    case = i + 1
    df = load_qfq(row.sym)
    sig = pd.Timestamp(row.date)
    pos = df.index[df.date == sig]
    assert len(pos), (row.sym, row.date)
    end = int(pos[0])                      # 确认日为最后一根, 不显示之后
    win = df.iloc[end - 119:end + 1].reset_index(drop=True)
    assert len(win) == 120
    # 校验: 确认日收盘≈ref
    assert abs(win.close.iloc[-1] / row.ref - 1) < 0.02, (row.sym, win.close.iloc[-1], row.ref)
    o, h, l, c, v = (win[x].values for x in ['open', 'high', 'low', 'close', 'volume'])
    full_c = df.close.values[:end + 1]
    def ma(n):
        s = pd.Series(full_c).rolling(n).mean().values
        return s[end - 119:end + 1]
    ma20, ma60 = ma(20), ma(60)
    fig, (ax, axv) = plt.subplots(2, 1, figsize=(10, 6), sharex=True,
                                  gridspec_kw={'height_ratios': [3, 1], 'hspace': 0.08})
    for j in range(120):
        up = c[j] >= o[j]; col = '#c0392b' if up else '#1e8449'
        ax.plot([j, j], [l[j], h[j]], color=col, lw=0.8)
        ax.add_patch(Rectangle((j - 0.35, min(o[j], c[j])), 0.7,
                               abs(c[j] - o[j]) or 0.001, facecolor=col, edgecolor=col))
        axv.bar(j, v[j], width=0.7, color=col, alpha=0.7)
    for series, color, label in [(ma20, '#2471a3', 'MA20'), (ma60, '#b7950b', 'MA60')]:
        xs = [j for j in range(120) if not np.isnan(series[j])]
        ax.plot(xs, series[xs], color=color, lw=1.2, label=label)
    ax.axhline(row.ref, color='#7d3c98', ls='--', lw=1.2, label=f'确认价 {row.ref:.2f}')
    ax.axhline(row.stop, color='#000000', ls=':', lw=1.4, label=f'失效位 {row.stop:.2f}')
    ax.annotate('确认日', xy=(119, c[-1]), xytext=(104, c[-1]),
                fontsize=10, color='#7d3c98',
                arrowprops=dict(arrowstyle='->', color='#7d3c98'))
    ax.set_title(f'案例{case} · {row.form} · 确认价 {row.ref:.2f} · '
                 f'失效位 {row.stop:.2f} · 止损宽 {row.stop_width*100:.1f}%', fontsize=13)
    ax.legend(loc='upper left', fontsize=9, ncol=4, framealpha=0.9)
    ax.grid(alpha=0.25); axv.grid(alpha=0.25)
    axv.set_ylabel('成交量', fontsize=9)
    ticks = list(range(0, 120, 20))
    axv.set_xticks(ticks)
    axv.set_xticklabels([f'{t-119}' for t in ticks], fontsize=8)
    axv.set_xlabel('距确认日交易日数', fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, f'case{case:02d}.png'), dpi=130)
    plt.close(fig)
    outcome = {'tp': '先摸+10%', 'sl': '先摸止损', 'neither': '60日内两者都未摸到'}[row.tp10_outcome]
    answers.append(dict(case=case, sym=row.sym, name=names.get(row.sym, '?'),
                        form=row.form, signal_date=row.date,
                        ref=round(float(row.ref), 2), stop=round(float(row.stop), 2),
                        stop_width_pct=round(float(row.stop_width) * 100, 1),
                        outcome_60d=outcome, r=round(float(row.r), 2),
                        mfe60_pct=round(float(row.mfe60) * 100, 1),
                        mae60_pct=round(float(row.mae60) * 100, 1),
                        close60_pct=round(float(row.close60) * 100, 1)))
    print(case, row.form, row.sym, row.date)

json.dump(dict(seed=seed, cases=answers),
          open(os.path.join(OUT, 'answers.json'), 'w'), ensure_ascii=False, indent=2)
print('seed', seed)
