"""止损后修复 → 二次入场研究

命题：突破-回踩-压缩形态被前高止损扫出后，若价格重新收复前高（"修复"），
      是否值得二次入场？二次入场的止损仍压在同一条前高线上，
      因此风险宽度更窄（价格已回到前高之上），R 的分布如何？

严格因果：
  - 止损判定用当根 low < pivot，出场价取 min(open, pivot)（跳空感知）
  - 修复判定用收盘价 close > pivot，入场用该日收盘（尾盘可执行）
  - 二次入场的移动止盈水位只用"昨日收盘"更新，当日出场判定用昨日水位
"""
import os
import numpy as np
import pandas as pd

ROOT = r'E:\00_programing\A股数据\research\pullback_strength'
OUT = os.path.join(ROOT, '05_breakout_setup')
DATA = os.path.join(ROOT, '01_data', 'stock_hfq')

HOLD = 60          # 首次持有上限（交易日）
MAX_REPAIR = 60    # 止损后最多观察多少交易日找修复
TRAIL = 0.15       # 移动止盈回撤容忍
HOLD2 = 60         # 二次入场持有上限


def sim_trail(o, h, l, c, i_entry, entry, stop0, hold=HOLD, trail=TRAIL):
    """从 i_entry 收盘入场，止损 stop0，收盘最高回撤 trail 出场"""
    n = len(c)
    stop, hw = stop0, entry
    exit_px, reason, hd = np.nan, 'end', 0
    for k in range(1, hold + 1):
        j = i_entry + k
        if j >= n:
            break
        hd = k
        if l[j] < stop:
            exit_px = o[j] if (np.isfinite(o[j]) and o[j] < stop) else stop
            reason = 'stop'
            break
        if c[j] > hw:
            hw = c[j]
        cand = hw * (1 - trail)
        if cand > stop:
            stop = cand
        exit_px, reason = c[j], 'time'
    if not np.isfinite(exit_px):
        j = min(i_entry + hold, n - 1)
        exit_px, reason = c[j], 'end'
    return exit_px, hd, reason, hw


def main():
    ev = pd.read_parquet(os.path.join(OUT, 'setup_events_scored.parquet'))
    ev['sym_full'] = ev['sym'].astype(str).str.zfill(6)
    fe = pd.read_parquet(os.path.join(ROOT, '02_build', 'features.parquet'))[
        ['sym', 'd1', 'atr_pct', 'box_h60', 'n_sig', 'macd_hist']]
    ev = ev.merge(fe, on=['sym', 'd1'], how='left')
    print(f'事件总数 {len(ev)}，涉及 {ev["sym_full"].nunique()} 只股票')

    rows = []
    miss = 0
    for sym, g in ev.groupby('sym_full'):
        mkt = 'SH' if sym[0] in '69' else 'SZ'
        fp = os.path.join(DATA, mkt, f'{sym}.parquet')
        if not os.path.exists(fp):
            miss += len(g)
            continue
        df = pd.read_parquet(fp)
        dt = pd.to_datetime(df['date'].astype(str))
        o = df['open'].to_numpy(float)
        h = df['high'].to_numpy(float)
        l = df['low'].to_numpy(float)
        c = df['close'].to_numpy(float)
        v = df['volume'].to_numpy(float)
        pos = {d: i for i, d in enumerate(dt)}
        n = len(c)

        for _, r in g.iterrows():
            i1 = pos.get(pd.Timestamp(str(r['d1'])))
            if i1 is None:
                continue
            piv = float(r['pivot'])
            e1 = float(r['entry'])
            w1 = float(r['width'])
            if not (np.isfinite(piv) and piv > 0 and e1 > piv):
                continue

            # ---- 1) 首次入场后是否触发止损（pivot 精确价）----
            seg_lo = l[i1 + 1:i1 + 1 + HOLD]
            hit = np.flatnonzero(seg_lo < piv)
            if len(hit) == 0:
                continue                      # 未止损，不进本研究的池子
            stop_day = int(hit[0]) + 1
            si = i1 + stop_day
            stop_px = o[si] if (np.isfinite(o[si]) and o[si] < piv) else piv
            r1_real = (stop_px - e1) / (e1 - piv)   # 实际 -1R 左右（跳空时更差）

            # ---- 2) 止损后寻找修复 ----
            end_scan = min(si + 1 + MAX_REPAIR, n)
            seg_c = c[si + 1:end_scan]
            rep = np.flatnonzero(seg_c > piv)
            rec = dict(sym=sym, d0=r['d0'], d1=str(r['d1']), year=int(r['year']),
                       pivot=piv, entry=e1, width=w1, atr_pct=r.get('atr_pct'),
                       box_h60=r.get('box_h60'), n_sig=r.get('n_sig'),
                       stop_day=stop_day, r1_real=r1_real)
            if len(rep) == 0:
                rec.update(repair=False, repair_days=np.nan, gap_above=np.nan,
                           depth=np.nan, w2=np.nan, R2=np.nan, pct2=np.nan,
                           hold2=np.nan, exit2=np.nan, reason2='none',
                           mfe2=np.nan, vol_rep=np.nan)
                rows.append(rec)
                continue

            ri = si + 1 + int(rep[0])
            repair_days = ri - si
            entry2 = c[ri]
            w2 = (entry2 - piv) / entry2
            # 破位深度：入场到止损日之间最低点相对前高的距离
            depth = (piv - l[i1:si + 1].min()) / piv
            v20 = v[max(0, ri - 20):ri].mean()
            vol_rep = v[ri] / v20 if v20 > 0 else np.nan

            # ---- 3) 二次入场：修复日收盘入，止损仍为前高 ----
            exit2, hd2, reason2, hw2 = sim_trail(o, h, l, c, ri, entry2, piv, HOLD2, TRAIL)
            risk2 = entry2 - piv
            R2 = (exit2 - entry2) / risk2 if risk2 > 0 else np.nan
            pct2 = exit2 / entry2 - 1
            hi2 = h[ri + 1:min(ri + 1 + HOLD2, n)]
            mfe2 = (hi2.max() - entry2) / entry2 if len(hi2) else np.nan

            # ---- 4) 连续两日确认版本（稳健性）----
            rep2 = np.flatnonzero((seg_c > piv) &
                                  np.r_[seg_c[1:] > piv, False]) if len(seg_c) > 1 else np.array([])
            if len(rep2):
                ri_b = si + 1 + int(rep2[0]) + 1       # 第二日收盘
                e2b = c[ri_b]
                ex_b, hd_b, rs_b, _ = sim_trail(o, h, l, c, ri_b, e2b, piv, HOLD2, TRAIL)
                R2b = (ex_b - e2b) / (e2b - piv) if e2b > piv else np.nan
            else:
                ri_b, e2b, R2b, hd_b, rs_b = np.nan, np.nan, np.nan, np.nan, 'none'

            rec.update(repair=True, repair_days=repair_days, gap_above=entry2 / piv - 1,
                       depth=depth, w2=w2, R2=R2, pct2=pct2, hold2=hd2,
                       exit2=exit2, reason2=reason2, mfe2=mfe2, vol_rep=vol_rep,
                       entry2=entry2, repair_date=str(dt[ri].date()),
                       R2_conf=R2b, repair_days_conf=(ri_b - si) if len(rep2) else np.nan)
            rows.append(rec)

    res = pd.DataFrame(rows)
    res.to_parquet(os.path.join(OUT, 'reentry_events.parquet'), index=False)
    print(f'止损事件 {len(res)}（缺数据 {miss}），其中修复 {int(res["repair"].sum())} '
          f'= {res["repair"].mean() * 100:.1f}%')
    return res


if __name__ == '__main__':
    r = main()
