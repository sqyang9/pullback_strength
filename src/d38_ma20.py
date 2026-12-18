# -*- coding: utf-8 -*-
"""
d38_ma20.py — 两问：
  A. 入场时"离均线太远"能否作为过滤（T1收盘相对MA20的距离 ma20_gap）
  B. 等回撤到MA20再开仓（延迟入场）是否优于 T1 立即入场
  C. 附带：更强压缩（T1振幅/缩量）阈值阶梯
全部在 F1 最佳组合（596笔）内测试，trail15% 出场，三段检验。
"""
import os
import numpy as np
import pandas as pd

ROOT = r'E:\00_programing\A股数据\research\pullback_strength'
OUT = os.path.join(ROOT, '05_breakout_setup')
DATA = os.path.join(ROOT, '01_data', 'stock_hfq')
H = 60

ev = pd.read_parquet(os.path.join(OUT, 'setup_events_scored.parquet')).reset_index(drop=True)
fe = pd.read_parquet(os.path.join(ROOT, '02_build', 'features.parquet'))
fe = fe[['sym', 'd1', 'ma20_gap', 'ma60_gap', 't1_range', 'vol_shrink', 'pull_depth', 'atr_pct', 'box_h60']]
ev = ev.merge(fe.drop_duplicates(['sym', 'd1']), on=['sym', 'd1'], how='left')

E = ev['entry'].to_numpy(float); P = ev['pivot'].to_numpy(float)
W = ev['width'].to_numpy(float); YR = pd.to_numeric(ev['year'], errors='coerce').to_numpy()
A = ev['atr_pct'].to_numpy(float); B = ev['box_h60'].to_numpy(float)
MG = ev['ma20_gap'].to_numpy(float); TR1 = ev['t1_range'].to_numpy(float)
VS = ev['vol_shrink'].to_numpy(float)
FL = ev[[f'fl{h}' for h in range(1, H+1)]].to_numpy(float)
FC = ev[[f'fc{h}' for h in range(1, H+1)]].to_numpy(float)
FO = ev[[f'fo{h}' for h in range(1, H+1)]].to_numpy(float)

F1 = (W >= .03) & (W < .05) & (W/A >= 1.2) & (B < .22) & np.isfinite(A) & np.isfinite(B)


def run(k, trail=.15, entry_px=None, start=0, hold=H):
    """entry_px/start 支持延迟入场（从T1后第start天起算）"""
    e = E[k] if entry_px is None else entry_px
    p = P[k]
    rs = e - p
    if not (rs > 0):
        return np.nan, 0
    stop, hw = p, e
    for h in range(start, min(start+hold, H)):
        cl = FC[k, h]
        if cl != cl:
            break
        lo = FL[k, h]
        if lo == lo and lo < stop:
            return (stop - e)/rs, h - start + 1
        if cl > hw:
            hw = cl
        c = hw*(1-trail)
        if c > stop:
            stop = c
    j = min(start+hold, H) - 1
    while j >= start and FC[k, j] != FC[k, j]:
        j -= 1
    if j < start:
        return np.nan, 0
    return (FC[k, j]-e)/rs, j-start+1


def seg(s_R, s_y):
    y = np.asarray(s_y, float); r = np.asarray(s_R, float)
    return (r[y <= 2018].mean(), r[(y >= 2019) & (y <= 2023)].mean(), r[y >= 2024].mean())


base_idx = np.flatnonzero(F1)
base = np.array([run(k)[0] for k in base_idx])
ok = np.isfinite(base); base_idx, base = base_idx[ok], base[ok]
base_y = YR[base_idx]
print(f'F1 基线 {len(base)} 笔 期望 {base.mean():+.3f}R 止损率 {(base <= -.999).mean()*100:.0f}%')
s1, s2, s3 = seg(base, base_y)
print(f'  三段 {s1:+.2f}/{s2:+.2f}/{s3:+.2f}')

# ---------- A. ma20_gap 过滤阶梯 ----------
print('\n===== A. 入场距MA20的过滤阶梯 =====')
rows = []
for thr in [None, .08, .06, .05, .04, .03, .02, .01, 0.0]:
    m = np.ones(len(base), bool) if thr is None else (MG[base_idx] <= thr)
    r = base[m]; y = base_y[m]
    if len(r) < 30:
        print(f'  gap≤{thr if thr is not None else "∞"}: n={len(r)} 样本不足'); continue
    a, b_, c = seg(r, y)
    print(f'  gap≤{thr if thr is not None else "—":>5}: n={len(r):3d} 期望{r.mean():+.3f}R '
          f'胜率{(r > 0).mean()*100:4.1f}% 止损率{(r <= -.999).mean()*100:3.0f}% '
          f'三段 {a:+.2f}/{b_:+.2f}/{c:+.2f}')
    rows.append({'规则': f'ma20_gap≤{thr}', 'n': len(r), 'R': r.mean(),
                 '胜率': (r > 0).mean(), '止损率': (r <= -.999).mean(),
                 'seg1': a, 'seg2': b_, 'seg3': c})
pd.DataFrame(rows).to_csv(os.path.join(OUT, 'ma20_filter_ladder.csv'), index=False, encoding='utf-8-sig')

# ---------- B. 延迟入场：等回撤到MA20 ----------
print('\n===== B. 等回撤到MA20再开仓（延迟入场）=====')
need = sorted(set(ev.loc[base_idx, 'sym'].astype(str)))
ohlc = {}
for s in need:
    mkt = 'SH' if s.startswith(('6', '9')) else 'SZ'
    fp = os.path.join(DATA, mkt, f'{s}.parquet')
    if not os.path.exists(fp):
        continue
    d = pd.read_parquet(fp)
    ohlc[s] = (d['date'].astype(str).to_numpy(),
               d['low'].to_numpy(float), d['close'].to_numpy(float),
               d['high'].to_numpy(float), d['volume'].to_numpy(float))

res, wait_days, miss = [], [], 0
for i, k in enumerate(base_idx):
    s = str(ev.loc[k, 'sym'])
    if s not in ohlc:
        miss += 1; continue
    dates, lo, cl, hi, vol = ohlc[s]
    i1 = np.searchsorted(dates, str(ev.loc[k, 'd1'])[:10])
    if i1 >= len(dates):
        miss += 1; continue
    ma20 = pd.Series(cl).rolling(20).mean().to_numpy()
    p = P[k]
    found = None
    for j in range(i1+1, min(i1+21, len(dates))):
        if cl[j] <= p:                     # 结构已坏，放弃
            break
        if lo[j] <= ma20[j]:               # 回踩到MA20，收盘仍在前高上 → 入场
            found = j; break
    if found is None:
        res.append({'k': k, 'R': np.nan, 'wait': np.nan}); continue
    e2 = cl[found]
    start = found - i1                     # 对应事件路径数组的偏移
    if start >= H:
        res.append({'k': k, 'R': np.nan, 'wait': np.nan}); continue
    # 用事件路径（fl/fc/fo）从 start 起算——注意路径以T1为0，start为偏移
    r2, hd2 = run(k, .15, entry_px=e2, start=start)
    res.append({'k': k, 'R': r2, 'wait': start})
R2 = pd.DataFrame(res)
print(f'  触发MA20入场 {R2["R"].notna().sum()}/{len(R2)} 笔（{R2["R"].notna().mean()*100:.0f}%），'
      f'未触发 {R2["R"].isna().sum()} 笔，缺数据 {miss}')
pair = pd.DataFrame({'k': base_idx, 'R0': base}).merge(R2, on='k')
vv = pair.dropna(subset=['R', 'R0'])
print(f'  配对可比较 {len(vv)} 笔：T1立即入 {vv["R0"].mean():+.3f}R → 等均线入 {vv["R"].mean():+.3f}R'
      f'（差 {vv["R"].mean()-vv["R0"].mean():+.3f}）')
print(f'  等均线入胜率 {(vv["R"] > 0).mean()*100:.1f}% vs 立即 {(vv["R0"] > 0).mean()*100:.1f}%  '
      f'止损率 {(vv["R"] <= -.999).mean()*100:.0f}% vs {(vv["R0"] <= -.999).mean()*100:.0f}%'
      f'  中位等待 {vv["wait"].median():.0f} 日')
s1, s2, s3 = seg(vv['R'].to_numpy(), YR[vv['k'].to_numpy()])
t1_, t2_, t3_ = seg(vv['R0'].to_numpy(), YR[vv['k'].to_numpy()])
print(f'  等均线三段 {s1:+.2f}/{s2:+.2f}/{s3:+.2f}  vs 立即 {t1_:+.2f}/{t2_:+.2f}/{t3_:+.2f}')
# 改善/恶化拆分
imp = (vv['R'] > vv['R0'] + .05).sum(); wor = (vv['R'] < vv['R0'] - .05).sum()
print(f'  逐笔：改善 {imp} 笔 / 恶化 {wor} 笔 / 基本不变 {len(vv)-imp-wor} 笔')
# 被止损的票里，等均线能否救
st = vv[vv['R0'] <= -.999]
print(f'  原止损笔 {len(st)} 笔：等均线后 {st["R"].mean():+.2f}R，其中救回（>0）{int((st["R"] > 0).sum())} 笔')

# ---------- C. 更强压缩阶梯 ----------
print('\n===== C. 更强压缩条件 =====')
for lab, m in [
    ('t1_range≤4%', TR1[base_idx] <= .04), ('t1_range≤3%', TR1[base_idx] <= .03),
    ('t1_range≤2.5%', TR1[base_idx] <= .025), ('t1_range≤2%', TR1[base_idx] <= .02),
    ('vol_shrink≤50%', VS[base_idx] <= .5), ('vol_shrink≤40%', VS[base_idx] <= .4),
    ('vol_shrink≤30%', VS[base_idx] <= .3),
    ('t1_range≤3% & gap≤4%', (TR1[base_idx] <= .03) & (MG[base_idx] <= .04)),
    ('t1_range≤3% & gap≤3%', (TR1[base_idx] <= .03) & (MG[base_idx] <= .03)),
]:
    r = base[m]; y = base_y[m]
    if len(r) < 25:
        print(f'  {lab}: n={len(r)} 样本不足'); continue
    a, b_, c = seg(r, y)
    print(f'  {lab:<22} n={len(r):3d} 期望{r.mean():+.3f}R 胜率{(r > 0).mean()*100:4.1f}% '
          f'止损{(r <= -.999).mean()*100:3.0f}% 三段 {a:+.2f}/{b_:+.2f}/{c:+.2f}')

# ---------- D. 三笔案例的处置 ----------
print('\n===== D. 三笔问题止损在新规则下 =====')
for s, dt in [('603606', '2018-08-01'), ('600037', '2013-06-03'), ('688219', '2023-02-15')]:
    k = np.flatnonzero((ev['sym'].astype(str) == s) & (ev['d1'].astype(str).str[:10] == dt))
    if not len(k):
        print(f'  {s} {dt}: 不在F1组合内'); continue
    k = k[0]
    row = pair[pair['k'] == k]
    r2 = row['R'].iloc[0] if len(row) else np.nan
    print(f'  {s} {dt}: gap={MG[k]*100:+.1f}%  T1即入 {run(k)[0]:+.2f}R  '
          f'等均线入 {r2:+.2f}R' + (f'（等{int(row["wait"].iloc[0])}日）' if r2 == r2 else '（未触发）'))
