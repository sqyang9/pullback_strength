"""止损后修复 → 等二次压缩再入场（d28）

d27 结论：修复日直接追必输（97% 再止损，止损宽度中位1.7%）。
本脚本把"修复日"视作新的突破起点，重新要求：
   ① 修复后不破前高（收盘 > pivot）
   ② 回落到前高附近：止损宽度 w=(close-pivot)/close 落在给定区间
   ③ 缩量（vol < 20日均量 × k）
   ④ 波动收缩（ATR5/ATR20 < k2）
入场=满足日收盘，止损=同一条前高，出场=最高收盘回落15%，最长60日。
"""
import os
import numpy as np
import pandas as pd

ROOT = r'E:\00_programing\A股数据\research\pullback_strength'
OUT = os.path.join(ROOT, '05_breakout_setup')
DATA = os.path.join(ROOT, '01_data', 'stock_hfq')
TRAIL, HOLD, WAIT = 0.15, 60, 30


def sim(o, h, l, c, i0, entry, stop0, hold=HOLD, trail=TRAIL):
    n = len(c)
    stop, hw = stop0, entry
    px, rs, hd = np.nan, 'end', 0
    for k in range(1, hold + 1):
        j = i0 + k
        if j >= n:
            break
        hd = k
        if l[j] < stop:
            px = o[j] if (np.isfinite(o[j]) and o[j] < stop) else stop
            rs = 'stop'
            break
        if c[j] > hw:
            hw = c[j]
        cand = hw * (1 - trail)
        if cand > stop:
            stop = cand
        px, rs = c[j], 'time'
    if not np.isfinite(px):
        j = min(i0 + hold, n - 1)
        px, rs = c[j], 'end'
    return px, hd, rs, hw


def atr_arr(h, l, c, n=20):
    pc = np.r_[np.nan, c[:-1]]
    tr = np.maximum(h - l, np.maximum(np.abs(h - pc), np.abs(l - pc)))
    return pd.Series(tr).rolling(n, min_periods=5).mean().to_numpy()


def main():
    rep = pd.read_parquet(os.path.join(OUT, 'reentry_events.parquet'))
    rep = rep[rep['repair']].copy()
    rows = []
    for sym, g in rep.groupby('sym'):
        mkt = 'SH' if sym[0] in '69' else 'SZ'
        fp = os.path.join(DATA, mkt, f'{sym}.parquet')
        if not os.path.exists(fp):
            continue
        df = pd.read_parquet(fp)
        dt = pd.to_datetime(df['date'].astype(str))
        o = df['open'].to_numpy(float); h = df['high'].to_numpy(float)
        l = df['low'].to_numpy(float); c = df['close'].to_numpy(float)
        v = df['volume'].to_numpy(float); n = len(c)
        pos = {d: i for i, d in enumerate(dt)}
        a5 = atr_arr(h, l, c, 5); a20 = atr_arr(h, l, c, 20)
        vma = pd.Series(v).rolling(20, min_periods=10).mean().shift(1).to_numpy()

        for _, r in g.iterrows():
            i = pos.get(pd.Timestamp(str(r['repair_date'])))
            if i is None:
                continue
            piv = float(r['pivot'])
            base = dict(sym=sym, d1=str(r['d1']), repair_date=str(r['repair_date']),
                        year=int(r['year']), pivot=piv, width=r['width'],
                        atr_pct=r['atr_pct'], repair_days=r['repair_days'])
            # ---- 纯回踩版本：修复后首次回到距前高 w 区间 ----
            for tag, lo_w, hi_w, vk, ak in [('B1 纯回踩1-5%', .01, .05, 99, 99),
                                            ('B2 回踩+缩量', .01, .05, 0.9, 99),
                                            ('B3 回踩+缩量+收缩', .01, .05, 0.9, 0.9),
                                            ('B4 回踩2-5%+缩量+收缩', .02, .05, 0.9, 0.9)]:
                rec = dict(base); rec['版本'] = tag
                ent_i = -1; broke = False
                for k in range(1, WAIT + 1):
                    j = i + k
                    if j >= n:
                        break
                    if c[j] < piv:          # 收盘失守前高 → 修复失败，作废
                        broke = True
                        break
                    w = (c[j] - piv) / c[j]
                    if not (lo_w <= w <= hi_w):
                        continue
                    if vk < 1 and not (np.isfinite(vma[j]) and v[j] < vma[j] * vk):
                        continue
                    if ak < 1:
                        if not (np.isfinite(a5[j]) and np.isfinite(a20[j]) and a5[j] < a20[j] * ak):
                            continue
                    ent_i = j
                    break
                if broke:
                    rec.update(入场=False, 原因='修复失守', n_days=np.nan)
                    rows.append(rec); continue
                if ent_i < 0:
                    rec.update(入场=False, 原因='窗口内未回踩', n_days=np.nan)
                    rows.append(rec); continue
                e = c[ent_i]; w = (e - piv) / e
                ex, hd, rs, hw = sim(o, h, l, c, ent_i, e, piv)
                hi = h[ent_i + 1:min(ent_i + 1 + HOLD, n)]
                rec.update(入场=True, 原因='ok', n_days=ent_i - i, entry2=e, w2=w,
                           R2=(ex - e) / (e - piv), pct2=ex / e - 1, hold2=hd,
                           reason2=rs, mfe2=(hi.max() - e) / e if len(hi) else np.nan)
                rows.append(rec)
    res = pd.DataFrame(rows)
    res.to_parquet(os.path.join(OUT, 'reentry_v2.parquet'), index=False)

    print(f'修复事件 {len(rep)}')
    for tag, d in res.groupby('版本'):
        ok = d[d['入场']]
        print(f'\n{tag}: 入场 {len(ok)}/{len(d)} = {len(ok)/len(d)*100:.1f}%  '
              f'修复失守 {(d["原因"]=="修复失守").mean()*100:.1f}%  '
              f'窗口未回踩 {(d["原因"]=="窗口内未回踩").mean()*100:.1f}%')
        if len(ok) == 0:
            continue
        a = ok['R2'].dropna()
        print(f'   胜率{(a>0).mean()*100:.1f}%  均值R={a.mean():.3f}  中位R={a.median():.2f}  '
              f'≥5R {(a>=5).mean()*100:.1f}%  w2中位{ok["w2"].median()*100:.2f}%  '
              f'金额均值{ok["pct2"].mean()*100:+.2f}%  金额中位{ok["pct2"].median()*100:+.2f}%  '
              f'再止损{(ok["reason2"]=="stop").mean()*100:.1f}%  平均持仓{ok["hold2"].mean():.0f}日')
    return res


if __name__ == '__main__':
    main()
