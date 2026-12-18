# -*- coding: utf-8 -*-
"""
d40_60min_precision.py — 60min 的第二用途：把入场精确到前高上方 0.5~3%（而不是等均线）

d39 结论回顾：等 60min 回踩 MA20H（≈5日线）触及率 88%，但入场价与 T1 收盘中位只差
-0.13%，R 与基线相关 0.982、64.9% 完全相同 —— 因为 T1 本身就是贴着 5 日线的压缩日，
"回踩 5 日线"几乎是必然而非筛选。MA40H/MA80H 更深，表现更差。

本章换个用法：既然止损位是前高 P，就用 60min 把入场压到 P 上方极近处，
使止损宽度从 3-5% 收到 0.5-3%，看 R 放大后账户口径是否有真实改善
（d38 的教训：R 放大常被 25% 仓位上限吃掉，必须看账户口径）。

族 B：T1 后 40 根小时 bar 内，首个 low <= P×(1+x) 且 close > P 的 bar 入场
      —— 收盘仍在前高上方（结构未坏），但已极度贴近止损位。
严格版：额外要求 close <= P×(1+x)，即收盘也贴在前高附近。
附加版：+当根阳线（close>open），确认回踩被买回。
"""
import os
import numpy as np
import pandas as pd

ROOT = r'E:\00_programing\A股数据\research\pullback_strength'
OUT = os.path.join(ROOT, '05_breakout_setup')
HOUR_ROOT = r'E:\00_programing\A股数据\kdata\parquet\hour\none'
DAY_NONE = r'E:\00_programing\A股数据\kdata\parquet\day\none'
HFQ = os.path.join(ROOT, '01_data', 'stock_hfq')
H, TRAIL, SEARCH_DAYS, START_CUT = 60, .15, 10, '2022-09-01'

ev = pd.read_parquet(os.path.join(OUT, 'setup_events_scored.parquet')).reset_index(drop=True)
fe = pd.read_parquet(os.path.join(ROOT, '02_build', 'features.parquet'))[
    ['sym', 'd1', 'atr_pct', 'box_h60', 'ma20_gap']]
ev = ev.merge(fe, on=['sym', 'd1'], how='left')
E = ev['entry'].to_numpy(float)
P = ev['pivot'].to_numpy(float)
W = ev['width'].to_numpy(float)
ATRP = ev['atr_pct'].to_numpy(float)
BOX = ev['box_h60'].to_numpy(float)
G20 = ev['ma20_gap'].to_numpy(float)
FL = ev[[f'fl{h}' for h in range(1, H + 1)]].to_numpy(float)
FC = ev[[f'fc{h}' for h in range(1, H + 1)]].to_numpy(float)
FO = ev[[f'fo{h}' for h in range(1, H + 1)]].to_numpy(float)
D1 = pd.to_datetime(ev['d1'])
YR = D1.dt.year.to_numpy()

mask = ((W >= .03) & (W < .05) & (W / ATRP >= 1.2) & (BOX < .22)
        & np.isfinite(ATRP) & np.isfinite(BOX))
combo = np.flatnonzero(mask)
combo = combo[D1.iloc[combo].to_numpy() >= np.datetime64(START_CUT)]
print(f'60min 区间内组合信号 {len(combo)} 笔')


def run_base(k, trail=TRAIL):
    e, p = E[k], P[k]
    rs = e - p
    if not (rs > 0):
        return np.nan, 0
    fl, fc, fo = FL[k], FC[k], FO[k]
    stop, hw = p, e
    for h in range(H):
        cl = fc[h]
        if cl != cl:
            break
        if fl[h] == fl[h] and fl[h] < stop:
            op = fo[h]
            px = op if (op == op and op < stop) else stop
            return (px - e) / rs, h + 1
        if cl > hw:
            hw = cl
        c = hw * (1 - trail)
        if c > stop:
            stop = c
    j = H - 1
    while j >= 0 and fc[j] != fc[j]:
        j -= 1
    return (fc[j] - e) / rs if j >= 0 else np.nan, j + 1


_cache = {}


def load_hour(sym):
    if sym in _cache:
        return _cache[sym]
    mkt = 'SH' if str(sym).startswith(('6', '9')) else 'SZ'
    fp = os.path.join(HOUR_ROOT, mkt, f'{sym}.parquet')
    fn = os.path.join(DAY_NONE, mkt, f'{sym}.parquet')
    fq = os.path.join(HFQ, mkt, f'{sym}.parquet')
    if not (os.path.exists(fp) and os.path.exists(fn) and os.path.exists(fq)):
        _cache[sym] = None
        return None
    h = pd.read_parquet(fp)[['datetime', 'open', 'high', 'low', 'close', 'volume']].copy()
    h['dt'] = h['datetime'].astype(str).str[:10]
    dn = pd.read_parquet(fn)[['datetime', 'close']]
    dn['dt'] = dn['datetime'].astype(str).str[:10]
    q = pd.read_parquet(fq)[['date', 'close']]
    q['dt'] = q['date'].astype(str).str[:10]
    fac = dn[['dt', 'close']].merge(q[['dt', 'close']], on='dt', suffixes=('_raw', '_hfq'))
    fac['f'] = fac['close_hfq'] / fac['close_raw']
    fac = fac[np.isfinite(fac['f']) & (fac['f'] > 0)][['dt', 'f']]
    h = h.merge(fac, on='dt', how='left')
    h['f'] = h['f'].ffill().bfill()
    for c in ['open', 'high', 'low', 'close']:
        h[c] = h[c].astype(float) * h['f'].astype(float)
    h = h.sort_values('datetime').reset_index(drop=True)
    h.attrs['days'] = np.sort(h['dt'].unique())
    _cache[sym] = h
    return h


def search_near_pivot(k, x, strict=False, bullish=False, vol_shrink=False, max_bars=SEARCH_DAYS * 4):
    sym = str(ev.loc[k, 'sym'])
    h = load_hour(sym)
    if h is None:
        return None
    p = P[k]
    d1 = str(ev.loc[k, 'd1'])[:10]
    seq = h[h['dt'] > d1].head(max_bars)
    for i, r in seq.iterrows():
        if not (r['low'] <= p * (1 + x)):
            continue
        if not (r['close'] > p):
            continue
        if strict and not (r['close'] <= p * (1 + x)):
            continue
        if bullish and not (r['close'] > r['open']):
            continue
        if vol_shrink:
            vm = h.loc[max(i - 20, 0):i - 1, 'volume'].mean()
            if not (vm == vm and r['volume'] < vm * .8):
                continue
        return {'entry_px': float(r['close']), 'bar_dt': r['datetime'], 'dt': r['dt'], 'i': i}
    return None


def run_from_hour(k, ent):
    e, p = ent['entry_px'], P[k]
    rs = e - p
    if not (rs > 0):
        return np.nan, 0
    h = load_hour(str(ev.loc[k, 'sym']))
    same = h[(h['dt'] == ent['dt']) & (h['datetime'] > ent['bar_dt'])]
    if (same['low'] < p).any():
        return -1.0, 1
    days = h.attrs['days']
    d1s = str(ev.loc[k, 'd1'])[:10]
    kk = int(np.searchsorted(days, ent['dt'])) - int(np.searchsorted(days, d1s))
    if kk < 1:
        return np.nan, 0
    ct = FC[k][kk - 1] if kk - 1 < H else np.nan
    hw = max(e, ct if ct == ct else e)
    stop = p
    c = hw * (1 - TRAIL)
    if c > stop:
        stop = c
    for hh in range(kk, H):
        cl = FC[k][hh]
        if cl != cl:
            break
        if FL[k][hh] == FL[k][hh] and FL[k][hh] < stop:
            op = FO[k][hh]
            px = op if (op == op and op < stop) else stop
            return (px - e) / rs, hh + 1
        if cl > hw:
            hw = cl
        c = hw * (1 - TRAIL)
        if c > stop:
            stop = c
    j = H - 1
    while j >= kk and FC[k][j] != FC[k][j]:
        j -= 1
    return (FC[k][j] - e) / rs if j >= kk else np.nan, j + 1


# ---------- 基线 ----------
rows = []
for k in combo:
    r0, h0 = run_base(k)
    rows.append({'k': k, 'sym': str(ev.loc[k, 'sym']), 'd1': D1.iloc[k], 'year': YR[k],
                 'P': P[k], 'w0': W[k], 'R0': r0, 'g20': G20[k]})
B = pd.DataFrame(rows).dropna(subset=['R0']).reset_index(drop=True)
print(f'基线 n={len(B)} 期望{B.R0.mean():+.3f} 中位{B.R0.median():+.2f} 胜率{(B.R0>0).mean()*100:.1f}% '
      f'止损率{(B.R0<=-.999).mean()*100:.0f}%')


def seg(v, y):
    v, y = np.asarray(v, float), np.asarray(y)
    out = []
    for lo, hi in [(2022, 2023), (2024, 2024), (2025, 2026)]:
        s = v[(y >= lo) & (y <= hi)]
        out.append(f'{s.mean():+.2f}(n={len(s)})' if len(s) else '—')
    return ' / '.join(out)


def acct(R, w):
    R, w = np.asarray(R, float), np.asarray(w, float)
    return (np.minimum(.01, .25 * w) * R).mean() * 100


print(f"\n基线账户口径 {acct(B.R0, B.w0):+.3f}%/笔")

print('\n=== 族 B：60min 等回踩前高附近（止损宽度 0.5~3%） ===')
res, det = [], {}
CFG = []
for x in [.005, .01, .015, .02, .03]:
    CFG.append((f'贴前高{x*100:.1f}% 触及', x, False, False, False))
    CFG.append((f'贴前高{x*100:.1f}% 收盘贴', x, True, False, False))
CFG += [(f'贴前高1.0% 收盘贴+阳线', .01, True, True, False),
        (f'贴前高1.5% 收盘贴+阳线', .015, True, True, False),
        (f'贴前高2.0% 收盘贴+阳线', .02, True, True, False),
        (f'贴前高1.5% 收盘贴+阳线+缩量', .015, True, True, True)]

for lab, x, st, bu, vs in CFG:
    recs = []
    for _, s in B.iterrows():
        ent = search_near_pivot(s['k'], x, st, bu, vs)
        if ent is None:
            recs.append({'k': s['k'], 'found': 0, 'R2': np.nan, 'entry2': np.nan})
        else:
            r2, h2 = run_from_hour(s['k'], ent)
            recs.append({'k': s['k'], 'found': 1, 'R2': r2, 'entry2': ent['entry_px']})
    D = pd.DataFrame(recs).merge(B, on='k')
    det[lab] = D
    t = D[D['found'] == 1].dropna(subset=['R2'])
    srt = np.sort(t.R2.to_numpy())[::-1]
    trim = (t.R2.sum() - srt[:5].sum()) / max(len(t) - 5, 1) if len(t) > 5 else np.nan
    w2 = (t['entry2'] - t['P']) / t['entry2']
    res.append((lab, len(t), t.R2.mean(), t.R2.median(), (t.R2 > 0).mean() * 100,
                (t.R2 <= -.999).mean() * 100, trim, acct(t.R2, w2), w2.median() * 100,
                seg(t.R2, t.year)))
    print(f'  {lab:26s} 触及{len(t):3d}/{len(D)} 期望{t.R2.mean():+6.3f} 中位{t.R2.median():+.2f} '
          f'胜率{(t.R2>0).mean()*100:5.1f}% 止损{(t.R2<=-.999).mean()*100:3.0f}% '
          f'账户{acct(t.R2, w2):+.3f}%/笔 宽度{w2.median()*100:.2f}%')

print('\n=== 汇总表 ===')
print(f"{'变体':26s}{'n':>4s}{'期望R':>8s}{'中位':>7s}{'胜率':>6s}{'止损率':>6s}{'剔Top5':>8s}{'账户%':>8s}{'宽度%':>7s}  分段")
print(f"{'基线T1收盘':26s}{len(B):4d}{B.R0.mean():+8.3f}{B.R0.median():+7.2f}"
      f"{(B.R0>0).mean()*100:5.1f}%{(B.R0<=-.999).mean()*100:5.0f}%"
      f"{(B.R0.sum()-np.sort(B.R0.to_numpy())[::-1][:5].sum())/(len(B)-5):+8.3f}"
      f"{acct(B.R0,B.w0):+8.3f}{B.w0.median()*100:7.2f}  {seg(B.R0,B.year)}")
for r in res:
    print(f'{r[0]:26s}{r[1]:4d}{r[2]:+8.3f}{r[3]:+7.2f}{r[4]:5.1f}%{r[5]:5.0f}%'
          f'{r[6]:+8.3f}{r[7]:+8.3f}{r[8]:7.2f}  {r[9]}')

# 大赢参与
print('\n大赢单（基线R>=3）参与：')
for lab in ['贴前高1.5% 收盘贴+阳线', '贴前高2.0% 收盘贴+阳线', '贴前高3.0% 触及']:
    D = det[lab]; big = D[D['R0'] >= 3]; got = big.dropna(subset=['R2'])
    print(f'  {lab:24s} 大赢{len(big)}笔 触及{len(got)}笔 基线R和{big.R0.sum():+.0f} → 小时{got.R2.sum():+.0f}')

pd.DataFrame(res, columns=['变体', 'n', '期望R', '中位R', '胜率%', '止损率%', '剔Top5',
                           '账户%每笔', '止损宽度%', '分段']).to_csv(
    os.path.join(OUT, 'min60_precision.csv'), index=False, encoding='utf-8-sig')
det['贴前高1.5% 收盘贴+阳线'].to_parquet(os.path.join(OUT, 'min60_precision_detail.parquet'))
print('\n保存完成')
