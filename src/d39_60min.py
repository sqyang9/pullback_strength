# -*- coding: utf-8 -*-
"""
d39_60min.py — 换一个级别找入场：60分钟回踩均线+压缩，能否修正"日线悬空入场"？

背景（d38 结论）：
 - 组合内三笔典型止损的 T1 收盘高于 MA20 达 3.7%~5.8%，止损只在前高下方 3-4%，
   价格回踩日线均线的自然波动必然打损 —— "悬空入场"诊断成立；
 - 但"等日线 MA20 再开仓"不成立：名义 +1.78R 是三重假象（Top5 撑、止损距离缩窄导致
   R 度量放大、25% 仓位上限抵消），剔 Top5 后反而略低于基线；且 20 日内从不回踩
   MA20 的 59 笔基线 +2.82R / 胜率 56%，等均线会系统性错过最强的一批。

用户的追问：日线级别贴不到均线，是"级别"问题而不是"价格没回踩"——突破太猛的票
在 60 分钟级别上照样会回踩小时均线。那么用小一级别（60min）找贴近均线的压缩点入场，
能否既消除悬空止损、又不放弃大赢家？

数据：kdata/parquet/hour/none（未复权，2022-08-16 起，4根/日）
      复权因子 = 日线 hfq 收盘 / 日线原始收盘（15:00 bar 校验误差 0.0%）

规则（严格因果）：
 - T1 收盘时点才确认信号，故最早入场 = T1 次日第一根小时 bar；
 - 在 T1 后 10 个交易日内（40 根 bar）寻找首个"小时低点触及 MA_H 且小时收盘 > 前高 P"
   的 bar，以该 bar 收盘价入场；止损仍为前高 P；出场沿用日线 trail 15%，
   机会窗口仍从 T1 起算 60 个交易日（与基线同窗口，只换入场点）。
 - 入场当日剩余 bar 用小时级别判止损（避免日线 low 包含入场前的前视）。

输出：各变体期望R / 中位 / 剔Top5 / 分段 / 账户口径 / 入场价差 / 大赢单参与率
"""
import os
import numpy as np
import pandas as pd

ROOT = r'E:\00_programing\A股数据\research\pullback_strength'
OUT = os.path.join(ROOT, '05_breakout_setup')
HOUR_ROOT = r'E:\00_programing\A股数据\kdata\parquet\hour\none'
DAY_NONE = r'E:\00_programing\A股数据\kdata\parquet\day\none'
HFQ = os.path.join(ROOT, '01_data', 'stock_hfq')
H = 60
TRAIL = .15
SEARCH_DAYS = 10          # T1 后 10 个交易日 ≈ 40 根小时 bar
START_CUT = '2022-09-01'  # 60min 数据自 2022-08-16 起，留 10 日缓冲

# ---------------- 组合信号（与 d31/d32 完全一致的口径） ----------------
ev = pd.read_parquet(os.path.join(OUT, 'setup_events_scored.parquet')).reset_index(drop=True)
fe = pd.read_parquet(os.path.join(ROOT, '02_build', 'features.parquet'))[
    ['sym', 'd1', 'atr_pct', 'box_h60']]
ev = ev.merge(fe, on=['sym', 'd1'], how='left')

E = ev['entry'].to_numpy(float)
P = ev['pivot'].to_numpy(float)
W = ev['width'].to_numpy(float)
ATRP = ev['atr_pct'].to_numpy(float)
BOX = ev['box_h60'].to_numpy(float)
FL = ev[[f'fl{h}' for h in range(1, H + 1)]].to_numpy(float)
FC = ev[[f'fc{h}' for h in range(1, H + 1)]].to_numpy(float)
FO = ev[[f'fo{h}' for h in range(1, H + 1)]].to_numpy(float)
D1 = pd.to_datetime(ev['d1'])
YR = D1.dt.year.to_numpy()

mask = ((W >= .03) & (W < .05) & (W / ATRP >= 1.2) & (BOX < .22)
        & np.isfinite(ATRP) & np.isfinite(BOX))
combo = np.flatnonzero(mask)
combo = combo[D1.iloc[combo].to_numpy() >= np.datetime64(START_CUT)]
print(f'60min 覆盖区间内的组合信号：{len(combo)} 笔')


def run_base(k, trail=TRAIL, entry_px=None, start=0):
    """基线出场（d1 后 start 日开始，可指定入场价）"""
    e = E[k] if entry_px is None else entry_px
    p = P[k]
    rs = e - p
    if not (rs > 0):
        return np.nan, 0, 'bad'
    fl, fc, fo = FL[k], FC[k], FO[k]
    stop, hw = p, e
    for h in range(start, H):
        cl = fc[h]
        if cl != cl:
            break
        lo = fl[h]
        if lo == lo and lo < stop:
            op = fo[h]
            px = op if (op == op and op < stop) else stop
            return (px - e) / rs, h + 1, 'trail'
        if cl > hw:
            hw = cl
        c = hw * (1 - trail)
        if c > stop:
            stop = c
    j = H - 1
    while j >= start and fc[j] != fc[j]:
        j -= 1
    if j < start:
        return np.nan, 0, 'bad'
    return (fc[j] - e) / rs, j + 1, 'time'


# ---------------- 小时数据加载（含复权因子） ----------------
_cache = {}


def load_hour(sym):
    if sym in _cache:
        return _cache[sym]
    mkt = 'SH' if str(sym).startswith(('6', '9')) else 'SZ'
    fp = os.path.join(HOUR_ROOT, mkt, f'{sym}.parquet')
    if not os.path.exists(fp):
        _cache[sym] = None
        return None
    h = pd.read_parquet(fp)[['datetime', 'open', 'high', 'low', 'close', 'volume']].copy()
    h['dt'] = h['datetime'].astype(str).str[:10]
    # 复权因子
    fn = os.path.join(DAY_NONE, mkt, f'{sym}.parquet')
    fq = os.path.join(HFQ, mkt, f'{sym}.parquet')
    if not (os.path.exists(fn) and os.path.exists(fq)):
        _cache[sym] = None
        return None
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
    # 小时均线（不含当根，因果）
    for n in (20, 40, 80):
        h[f'ma{n}'] = h['close'].shift(1).rolling(n).mean()
    h['vma20'] = h['volume'].shift(1).rolling(20).mean()
    # 小时振幅（近4根 vs 近20根中位）
    rng = (h['high'] - h['low']) / h['close'].shift(1)
    h['amp4'] = rng.rolling(4).mean().shift(1)
    h['amp20med'] = rng.rolling(20).median().shift(1)
    h.attrs['days'] = np.sort(h['dt'].unique())
    _cache[sym] = h
    return h


def search_entry(k, ma_col='ma20', vol_shrink=False, compress=False, max_bars=None):
    """在 T1 次日开始时点后寻找首个满足条件的小时 bar 入场"""
    sym = str(ev.loc[k, 'sym'])
    h = load_hour(sym)
    if h is None:
        return None
    p = P[k]
    d1 = str(ev.loc[k, 'd1'])[:10]
    after = h[h['dt'] > d1]
    if len(after) == 0:
        return None
    mb = SEARCH_DAYS * 4 if max_bars is None else max_bars
    seq = after.head(mb)
    for i, r in seq.iterrows():
        ma = r[ma_col]
        if not (ma == ma):
            continue
        if not (r['low'] <= ma):          # 未触及均线
            continue
        if not (r['close'] > p):          # 收盘跌破前高 → 结构已坏，不入场
            continue
        if vol_shrink and not (r['volume'] < r['vma20'] * .8 if r['vma20'] == r['vma20'] else False):
            continue
        if compress and not (r['amp4'] < r['amp20med'] * .7 if r['amp20med'] == r['amp20med'] else False):
            continue
        return {'entry_px': float(r['close']), 'bar_dt': r['datetime'], 'dt': r['dt'],
                'ma': float(ma), 'gap': float(r['close'] / ma - 1)}
    return None


def run_from_hour(k, ent):
    """从小时入场点起模拟：入场当日剩余 bar 判止损，之后走日线 trail"""
    e = ent['entry_px']
    p = P[k]
    rs = e - p
    if not (rs > 0):
        return np.nan, 0, 'bad'
    sym = str(ev.loc[k, 'sym'])
    h = load_hour(sym)
    day = ent['dt']
    same = h[(h['dt'] == day) & (h['datetime'] > ent['bar_dt'])]
    if (same['low'] < p).any():                     # 当日剩余时段打损
        return -1.0, 1, 'intraday_stop'
    # 入场日在 d1 后的第 k 日（1-based，用该股真实交易日序列计算，避免节假日误差）
    days = h.attrs['days']
    d1s = str(ev.loc[k, 'd1'])[:10]
    i0 = int(np.searchsorted(days, d1s))
    i1 = int(np.searchsorted(days, day))
    kk = i1 - i0
    if kk < 1:
        return np.nan, 0, 'bad'
    close_today = FC[k][kk - 1] if kk - 1 < H else np.nan
    hw = max(e, close_today if close_today == close_today else e)
    stop = p
    c = hw * (1 - TRAIL)
    if c > stop:
        stop = c
    for hh in range(kk, H):                          # 次日开始
        cl = FC[k][hh]
        if cl != cl:
            break
        lo = FL[k][hh]
        if lo == lo and lo < stop:
            op = FO[k][hh]
            px = op if (op == op and op < stop) else stop
            return (px - e) / rs, hh + 1, 'trail'
        if cl > hw:
            hw = cl
        c = hw * (1 - TRAIL)
        if c > stop:
            stop = c
    j = H - 1
    while j >= kk and FC[k][j] != FC[k][j]:
        j -= 1
    if j < kk:
        return np.nan, 0, 'bad'
    return (FC[k][j] - e) / rs, j + 1, 'time'


# ---------------- 1. 基线 ----------------
rows = []
for k in combo:
    r0, h0, s0 = run_base(k)
    rows.append({'k': k, 'sym': str(ev.loc[k, 'sym']), 'd1': D1.iloc[k], 'year': YR[k],
                 'P': P[k], 'w0': W[k], 'R0': r0, 'hold0': h0, 'why0': s0})
B = pd.DataFrame(rows).dropna(subset=['R0']).reset_index(drop=True)
print(f'基线可统计 {len(B)} 笔，期望 {B.R0.mean():+.3f}R 中位 {B.R0.median():+.2f}R '
      f'胜率 {(B.R0 > 0).mean() * 100:.1f}%')


def seg_stats(v, y):
    v = np.asarray(v, float); y = np.asarray(y)
    out = []
    for lo, hi in [(2022, 2023), (2024, 2024), (2025, 2026)]:
        s = v[(y >= lo) & (y <= hi)]
        out.append(f'{s.mean():+.2f}(n={len(s)})' if len(s) else '—')
    return ' / '.join(out)


def summarize(tag, sub, R):
    R = np.asarray(R, float)
    ok = np.isfinite(R)
    R, yy = R[ok], sub['year'].to_numpy()[ok]
    srt = np.sort(R)[::-1]
    trim = (R.sum() - srt[:5].sum()) / max(len(R) - 5, 1)
    return (tag, len(R), R.mean(), np.median(R), (R > 0).mean() * 100, trim,
            seg_stats(R, yy))


# ---------------- 2. 小时级变体 ----------------
VARIANTS = []
for ma_col, ma_lab in [('ma20', 'MA20H(5日)'), ('ma40', 'MA40H(10日)'), ('ma80', 'MA80H(20日)')]:
    VARIANTS.append((f'{ma_lab} 仅触及', ma_col, False, False))
    VARIANTS.append((f'{ma_lab} +缩量', ma_col, True, False))
    VARIANTS.append((f'{ma_lab} +压缩', ma_col, False, True))

res = []
detail = {}
for lab, ma_col, vs, cp in VARIANTS:
    recs = []
    for _, s in B.iterrows():
        k = s['k']
        ent = search_entry(k, ma_col, vs, cp)
        if ent is None:
            recs.append({'k': k, 'found': 0, 'R2': np.nan, 'entry2': np.nan, 'gap': np.nan})
            continue
        r2, h2, w2 = run_from_hour(k, ent)
        recs.append({'k': k, 'found': 1, 'R2': r2, 'entry2': ent['entry_px'],
                     'gap': ent['gap'], 'why2': w2})
    D = pd.DataFrame(recs).merge(B[['k', 'year', 'w0', 'P', 'R0']], on='k')
    detail[lab] = D
    tr = D[D['found'] == 1].dropna(subset=['R2'])
    res.append(summarize(lab, tr, tr['R2']))
    print(f'  {lab:24s} 触及 {len(tr):3d}/{len(D)} ({len(tr)/len(D)*100:.0f}%) '
          f'期望 {tr.R2.mean():+.3f} 中位 {tr.R2.median():+.2f}')

print('\n=== 小时级变体汇总（仅触及后入场的子样本） ===')
print(f"{'变体':26s}{'n':>5s}{'期望R':>9s}{'中位':>7s}{'胜率':>7s}{'剔Top5':>8s}  分段2022-23/24/25-26")
for t in res:
    print(f'{t[0]:26s}{t[1]:5d}{t[2]:+9.3f}{t[3]:+7.2f}{t[4]:6.1f}%{t[5]:+8.3f}  {t[6]}')

# ---------------- 3. 关键诊断 ----------------
print('\n=== 诊断 ===')
# 3.1 触及 vs 未触及的基线质量（是否又选择性错过强势票）
for lab in ['MA20H(5日) 仅触及', 'MA40H(10日) 仅触及']:
    D = detail[lab]
    f1 = D[D['found'] == 1]; f0 = D[D['found'] == 0]
    print(f'{lab}: 触及n={len(f1)} 基线均值{f1.R0.mean():+.2f} | '
          f'未触及n={len(f0)} 基线均值{f0.R0.mean():+.2f} 胜率{(f0.R0 > 0).mean() * 100:.0f}%')

# 3.2 入场价差（小时入场价 vs T1 收盘价）
for lab in ['MA20H(5日) 仅触及']:
    D = detail[lab]; f1 = D[D['found'] == 1].dropna(subset=['entry2'])
    dlt = (f1['entry2'] / E[f1['k'].to_numpy()] - 1) * 100
    print(f'{lab} 入场价 vs T1收盘: 中位 {dlt.median():+.2f}% 均值 {dlt.mean():+.2f}% '
          f'高于T1占比 {(dlt > 0).mean() * 100:.0f}%')

# 3.3 账户口径（1%风险 / 25%仓位上限）
def acct(R, w):
    R = np.asarray(R, float); w = np.asarray(w, float)
    f = np.minimum(.01, .25 * w)
    return (f * R).mean() * 100


print('\n账户口径（%/笔，1%风险·25%仓上限）:')
wb = B['w0'].to_numpy(); Rb = B['R0'].to_numpy()
print(f"  基线（全部{len(B)}笔）           {acct(Rb, wb):+.3f}%")
for lab in ['MA20H(5日) 仅触及', 'MA20H(5日) +缩量', 'MA20H(5日) +压缩', 'MA40H(10日) 仅触及']:
    D = detail[lab]; f1 = D[D['found'] == 1].dropna(subset=['entry2', 'R2'])
    w2 = (f1['entry2'] - f1['P']) / f1['entry2']
    print(f'  {lab:26s} 触及子样本 {acct(f1["R2"], w2):+.3f}%  '
          f'（其基线口径 {acct(f1["R0"], f1["w0"]):+.3f}%）')

# 3.4 大赢单参与率（基线 R>=3）
print('\n大赢单（基线R>=3）参与情况:')
for lab in ['MA20H(5日) 仅触及', 'MA40H(10日) 仅触及']:
    D = detail[lab]
    big = D[D['R0'] >= 3]
    if len(big) == 0:
        continue
    got = big.dropna(subset=['R2'])
    print(f'  {lab}: 大赢共{len(big)}笔，触及{len(got)}笔；'
          f'基线R合计 {big.R0.sum():+.0f} → 小时入场 {got.R2.sum() if len(got) else 0:+.0f}')

# ---------------- 4. 保存 ----------------
allres = pd.DataFrame(res, columns=['变体', 'n', '期望R', '中位R', '胜率%', '剔Top5', '分段'])
allres.to_csv(os.path.join(OUT, 'min60_variants.csv'), index=False, encoding='utf-8-sig')
base_row = pd.DataFrame([('基线 T1收盘入场', len(B), B.R0.mean(), B.R0.median(),
                          (B.R0 > 0).mean() * 100,
                          (B.R0.sum() - np.sort(B.R0.to_numpy())[::-1][:5].sum()) / (len(B) - 5),
                          seg_stats(B.R0, B.year))],
                        columns=['变体', 'n', '期望R', '中位R', '胜率%', '剔Top5', '分段'])
pd.concat([base_row, allres]).to_csv(os.path.join(OUT, 'min60_variants.csv'),
                                     index=False, encoding='utf-8-sig')
detail['MA20H(5日) 仅触及'].to_parquet(os.path.join(OUT, 'min60_detail_ma20.parquet'))
B.to_parquet(os.path.join(OUT, 'min60_base.parquet'))
print('\n保存完成')
