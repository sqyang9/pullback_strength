# -*- coding: utf-8 -*-
r"""d76_vcp_sl_audit.py — 拟合曲线 SL 版 VCP 的逐字复刻审计（只读研究）

目的：把 d75_vcp_sl.py 的「语义等价实现」与通达信公式的逐字语义放在同一批
A3 触发点上对照，量化三件事：

  1. d75 把「确认日」当区间端点，导致触发日自己被算进 DINGH1（11% 的信号），
     把 A1 从「三个顶是否等高」偷换成「突破日 high 是否离最低顶 <5%」；
  2. d75 的 DL 含触发日 low（通达信 FINDLOW(L,1,TDING1,1) 不含当日），
     会误杀“盘中跌破、收盘拉回”的突破；
  3. d75 直接用最近 4 个 DI / 3 个 DING，不校验事件顺序；当最近一个极值是顶、
     或 SL 出现平台导致 DI/DING 不交替时，DINGH1 对应的并不是「顶1」。

本脚本对每个 A3 触发点同时算：
  old   = d75 现有口径（确认日做端点、DL 含当日）
  exact = 通达信逐字口径（极值日做端点、DL 不含当日、事件顺序校验）

并输出精确口径的逐笔结果与统计，供 VCP_SL_AUDIT.md 引用。不覆盖 d75 任何产物。

用法：
    python src/d76_vcp_sl_audit.py --workers 8
    python src/d76_vcp_sl_audit.py --limit 200 --workers 4   # 小样本
"""
import os
import sys
import json
import argparse
import numpy as np
import pandas as pd
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import d50_fix_price_base as d50
import d66_nrl_stop as d66

FIX = d50.OUT
OUT_PQ = os.path.join(FIX, 'vcp_sl_audit.parquet')
OUT_JSON = os.path.join(FIX, 'vcp_sl_audit.json')

N_SLOPE, K_SLOPE = 10, 5
EMA1, EMA2 = 10, 2
A1_MAX = 0.05
A2_MIN = -0.02
HHV_N = 20
H = 60
MIN_T = 60
EPISODE_GAP = 20          # 去重：同股 20 日内只算一次“信号事件”


def slope_series(c, n=N_SLOPE):
    x = np.arange(n, dtype=float)
    den = n * float((x * x).sum()) - float(x.sum()) ** 2
    out = np.zeros(len(c), dtype=float)
    if len(c) >= n:
        w = np.lib.stride_tricks.sliding_window_view(c, n)
        num = n * (w @ x) - float(x.sum()) * w.sum(axis=1)
        out[n - 1:] = num / den
    return out


def ema(x, n):
    return pd.Series(np.asarray(x, dtype=float)).ewm(span=n, adjust=False).mean().to_numpy()


def fit_sl(c):
    return ema(ema(slope_series(c, N_SLOPE) * K_SLOPE + c, EMA1), EMA2)


def extrema(sl):
    p1, p2 = np.roll(sl, 1), np.roll(sl, 2)
    di = (p1 < p2) & (p1 < sl)
    ding = (p1 > p2) & (p1 > sl)
    di[:2] = False
    ding[:2] = False
    return di, ding


def _f(x):
    try:
        v = float(x)
    except Exception:
        return np.nan
    return v if np.isfinite(v) else np.nan


def scan_one(arg):
    mkt, sym, fp = arg
    try:
        m = d50.load_raw(mkt, sym, fp)
        if m is None or len(m) < MIN_T + 30:
            return None
        adj, _ = d50.build_adj(m)
        c, h, l, o, v = (adj[k] for k in ('c', 'h', 'l', 'o', 'v'))
        n = len(c)
        if not (np.all(np.isfinite(c)) and np.all(c > 0) and
                np.all(np.isfinite(h)) and np.all(np.isfinite(l))):
            return None
        d = m['d'].to_numpy()

        sl = fit_sl(c)
        di, ding = extrema(sl)
        di_pos, ding_pos = np.flatnonzero(di), np.flatnonzero(ding)
        hhv = pd.Series(h).rolling(HHV_N).max().to_numpy()
        trig = np.flatnonzero((h >= hhv - 1e-9) & (c > o) &
                              np.isfinite(hhv) & (np.arange(n) >= MIN_T))

        cnt = dict(stocks=1, bars=n, a3=0,
                   old_struct=0, old_a1=0, old_a2=0, old_sig=0,
                   order_fail=0, struct_exact=0, exact_a1=0, exact_a2=0,
                   exact_sig=0, both=0, only_old=0, only_exact=0,
                   di_at_t=0, di_at_t_old_sig=0)
        rows = []

        for t in trig:
            t = int(t)
            cnt['a3'] += 1
            kb = np.searchsorted(di_pos, t, 'right')
            kg = np.searchsorted(ding_pos, t, 'right')
            if kb < 4 or kg < 3:
                continue
            cnt['old_struct'] += 1

            # ---------- old：d75 现有口径 ----------
            b = di_pos[kb - 4:kb]          # 确认日，升序：底4→底1
            g = ding_pos[kg - 3:kg]        # 确认日，升序：顶3→顶1
            old_h1 = float(h[b[2]:b[3] + 1].max())
            old_h2 = float(h[b[1]:b[2] + 1].max())
            old_h3 = float(h[b[0]:b[1] + 1].max())
            old_maxh = max(old_h1, old_h2, old_h3)
            old_minh = min(old_h1, old_h2, old_h3)
            old_a1 = old_minh > 0 and (old_maxh - old_minh) / old_minh < A1_MAX
            if old_a1:
                cnt['old_a1'] += 1
            old_dil1 = float(l[g[1]:g[2] + 1].min())
            old_dil2 = float(l[g[0]:g[1] + 1].min())
            old_dl = float(l[g[2]:t + 1].min())
            old_a2 = (old_dil2 > 0 and (old_dil1 - old_dil2) / old_dil2 > A2_MIN
                      and old_dl > old_dil1)
            if old_a1 and old_a2:
                cnt['old_a2'] += 1
            old_sig = bool(old_a1 and old_a2 and c[t] > old_dil1)
            if old_sig:
                cnt['old_sig'] += 1
            if b[3] == t:
                cnt['di_at_t'] += 1
                if old_sig:
                    cnt['di_at_t_old_sig'] += 1

            # ---------- exact：通达信逐字口径 ----------
            # 极值日 = 确认日 - 1；事件顺序必须是
            #   底4 < 顶3 < 底3 < 顶2 < 底2 < 顶1 < 底1 < 触发日
            B = b - 1
            G = g - 1
            ordered = bool(B[0] < G[0] < B[1] < G[1] < B[2] < G[2] < B[3] < t)
            if not ordered:
                cnt['order_fail'] += 1
                if old_sig:
                    cnt['only_old'] += 1
                continue
            cnt['struct_exact'] += 1

            # FINDHIGH(H, TDI1, TDI2-TDI1, 1) = [底2+1, 底1]
            h1 = float(h[B[2] + 1:B[3] + 1].max())
            h2 = float(h[B[1] + 1:B[2] + 1].max())
            h3 = float(h[B[0] + 1:B[1] + 1].max())
            maxh, minh = max(h1, h2, h3), min(h1, h2, h3)
            if minh <= 0:
                continue
            a1_amp = (maxh - minh) / minh
            a1 = a1_amp < A1_MAX
            if a1:
                cnt['exact_a1'] += 1

            # FINDLOW(L, TDING1, TDING2-TDING1, 1) = [顶2+1, 顶1]
            dil1 = float(l[G[1] + 1:G[2] + 1].min())
            dil2 = float(l[G[0] + 1:G[1] + 1].min())
            # FINDLOW(L, 1, TDING1, 1) = [顶1, 昨日]，不含触发日
            dl = float(l[G[2]:t].min()) if t > G[2] else np.nan
            if not (dil2 > 0 and np.isfinite(dl)):
                continue
            a2_gap = (dil1 - dil2) / dil2
            a2 = (a2_gap > A2_MIN) and (dl > dil1)
            if a1 and a2:
                cnt['exact_a2'] += 1
            exact_sig = bool(a1 and a2)
            if exact_sig:
                cnt['exact_sig'] += 1
            if old_sig and exact_sig:
                cnt['both'] += 1
            elif exact_sig:
                cnt['only_exact'] += 1
            elif old_sig:
                cnt['only_old'] += 1

            # 只保留逐字口径通过的信号，避免把 100 多万条结构化触发点全部堆进内存
            if not exact_sig:
                continue

            E = float(c[t])
            if not np.isfinite(E) or E <= 0:
                continue
            # 精确口径下，结构止损是最近一个抬高的低点 DL；DIL1 只是前一个底
            width_dl = (E - dl) / E
            width_dil1 = (E - dil1) / E
            depth1 = (h1 - dl) / h1 if h1 > 0 else np.nan
            depth2 = (h2 - dil1) / h2 if h2 > 0 else np.nan
            depth3 = (h3 - dil2) / h3 if h3 > 0 else np.nan

            row = dict(
                mkt=mkt, sym=str(sym), d=str(d[t])[:10], t=t,
                entry=E, high=float(h[t]), low=float(l[t]), open=float(o[t]),
                b4=int(B[0]), b3=int(B[1]), b2=int(B[2]), b1=int(B[3]),
                g3=int(G[0]), g2=int(G[1]), g1=int(G[2]),
                h1=h1, h2=h2, h3=h3, maxh=maxh, minh=minh, a1_amp=float(a1_amp),
                dil1=dil1, dil2=dil2, dl=dl, a2_gap=float(a2_gap),
                width_dl=float(width_dl), width_dil1=float(width_dil1),
                depth1=float(depth1), depth2=float(depth2), depth3=float(depth3),
                span=int(t - B[0]), old_sig=old_sig, sig=exact_sig, di_at_t=bool(b[3] == t),
                a1_old=float((old_maxh - old_minh) / old_minh) if old_minh > 0 else np.nan,
                old_h1=old_h1, old_dl=old_dl,
                dl_ok=False, dil1_ok=False,
            )
            # 结果窗口只做事后统计；分别用 DL / DIL1 两个止损锚
            if t + H + 1 <= n:
                for tag, stop in (('dl', dl), ('dil1', dil1)):
                    if E <= stop:
                        continue
                    res = d66.outcome(adj, t, E, stop, H=H)
                    if res is None:
                        continue
                    for k in ('mfe20', 'mfe60', 'ret20', 'ret60', 'mae20',
                              'r_stop', 'r_trail', 'hold'):
                        row[f'{tag}_{k}'] = _f(res[k])
                    row[f'{tag}_ok'] = True
            rows.append(row)
        return dict(rows=rows, cnt=cnt)
    except Exception:
        return None


def _dedupe(d, gap=EPISODE_GAP):
    x = d.sort_values(['sym', 't']).copy()
    first = x.groupby('sym').t.diff().gt(gap).fillna(True)
    return x[first]


def summarise(d, total):
    out = dict(stocks=int(total['stocks']), bars=int(total['bars']), a3=int(total['a3']))
    for k in ('old_struct', 'old_a1', 'old_a2', 'old_sig',
              'order_fail', 'struct_exact', 'exact_a1', 'exact_a2', 'exact_sig',
              'both', 'only_old', 'only_exact', 'di_at_t', 'di_at_t_old_sig'):
        out[k] = int(total[k])
    out['order_fail_pct_of_old_struct'] = round(100 * total['order_fail'] / max(1, total['old_struct']), 2)
    out['di_at_t_pct_of_old_struct'] = round(100 * total['di_at_t'] / max(1, total['old_struct']), 2)
    out['exact_minus_old'] = int(total['exact_sig'] - total['old_sig'])

    ok = d[d.sig.fillna(False).astype(bool) & d.dl_ok.fillna(False).astype(bool)].copy()
    out['with_result'] = int(len(ok))

    def pct(x, cond):
        return round(float(100 * cond(x).mean()), 2) if len(x) else float('nan')

    if len(ok):
        out['hit20_dl'] = pct(ok, lambda x: x.dl_mfe20 >= .10)
        out['hit60_dl'] = pct(ok, lambda x: x.dl_mfe60 >= .20)
        out['ret20_dl_med'] = round(float(100 * ok.dl_ret20.median()), 2)
        out['mfe20_dl_med'] = round(float(100 * ok.dl_mfe20.median()), 2)
        out['r_trail_dl'] = round(float(ok.dl_r_trail.mean()), 4)
        out['mae20_dl_med'] = round(float(100 * ok.dl_mae20.median()), 2)
        out['hit20_dil1'] = pct(ok, lambda x: x.dil1_mfe20 >= .10)
        out['hit60_dil1'] = pct(ok, lambda x: x.dil1_mfe60 >= .20)
        out['ret20_dil1_med'] = round(float(100 * ok.dil1_ret20.median()), 2)
        out['r_trail_dil1'] = round(float(ok.dil1_r_trail.mean()), 4)
        out['width_dl_med'] = round(float(100 * ok.width_dl.median()), 2)
        out['width_dl_3_5'] = pct(ok, lambda x: (x.width_dl >= .03) & (x.width_dl < .05))
        out['width_dl_le5'] = pct(ok, lambda x: x.width_dl < .05)
        out['width_dil1_med'] = round(float(100 * ok.width_dil1.median()), 2)
        out['width_dil1_3_5'] = pct(ok, lambda x: (x.width_dil1 >= .03) & (x.width_dil1 < .05))
        out['a1_med'] = round(float(100 * ok.a1_amp.median()), 2)
        out['a2_med'] = round(float(100 * ok.a2_gap.median()), 2)
        out['depth_monotonic'] = pct(ok, lambda x: (x.depth1 < x.depth2) & (x.depth2 < x.depth3))
        out['span_med'] = int(ok.span.median())
        out['span_p10'] = int(ok.span.quantile(.10))
        out['span_p90'] = int(ok.span.quantile(.90))

        ep = _dedupe(ok)
        out['episodes_20d'] = int(len(ep))
        out['episode_hit20'] = pct(ep, lambda x: x.dl_mfe20 >= .10)
        out['episode_hit60'] = pct(ep, lambda x: x.dl_mfe60 >= .20)
        out['episode_ret20_med'] = round(float(100 * ep.dl_ret20.median()), 2)
        out['episode_r_trail'] = round(float(ep.dl_r_trail.mean()), 4)

        # 旧口径也 pass 的子集 vs 只在精确口径下 pass 的子集
        common = ok[ok.old_sig]
        newonly = ok[~ok.old_sig]
        for tag, x in (('common', common), ('newonly', newonly)):
            out[f'{tag}_n'] = int(len(x))
            if len(x):
                out[f'{tag}_hit20'] = pct(x, lambda z: z.dl_mfe20 >= .10)
                out[f'{tag}_ret20_med'] = round(float(100 * x.dl_ret20.median()), 2)
        # 旧口径 DINGH1 污染样本（DI 在触发日确认）
        cont = ok[ok.di_at_t]
        out['di_at_t_n'] = int(len(cont))
        if len(cont):
            out['di_at_t_a1_med'] = round(float(100 * cont.a1_amp.median()), 2)
            out['di_at_t_a1old_med'] = round(float(100 * cont.a1_old.median()), 2)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--limit', type=int, default=0, help='只扫前 N 只股票（调试）')
    args = ap.parse_args()

    files = d50.file_list()
    if args.limit:
        files = files[:args.limit]
    print(f'[d76] files={len(files)} workers={args.workers}')
    total = {k: 0 for k in ('stocks', 'bars', 'a3',
                            'old_struct', 'old_a1', 'old_a2', 'old_sig',
                            'order_fail', 'struct_exact', 'exact_a1', 'exact_a2',
                            'exact_sig', 'both', 'only_old', 'only_exact',
                            'di_at_t', 'di_at_t_old_sig')}
    rows = []
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        for k, res in enumerate(ex.map(scan_one, files, chunksize=8), 1):
            if res is None:
                continue
            for key in total:
                total[key] += res['cnt'].get(key, 0)
            rows.extend(res['rows'])
            if k % 500 == 0:
                print(f'[d76] scanned {k}/{len(files)} exact={len(rows)}')

    d = pd.DataFrame(rows)
    d.to_parquet(OUT_PQ, index=False)
    s = summarise(d, total)
    with open(OUT_JSON, 'w', encoding='utf-8') as f:
        json.dump(dict(summary=s, semantics=dict(
            old='d75: confirmation-day endpoints; DL includes trigger day',
            exact='TDX: extremum-day endpoints; DL=[top1, t-1]; order check B4<T3<B3<T2<B2<T1<B1<t',
            episode_gap=EPISODE_GAP)), f, ensure_ascii=False, indent=2, default=float)
    print('[d76] summary', json.dumps(s, ensure_ascii=False, default=float)[:1200])


if __name__ == '__main__':
    main()
