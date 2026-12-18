# -*- coding: utf-8 -*-
r"""d76_a3_baseline.py — A3 触发池的匹配基准（只读）

d75/VCP_SL.md 把 VCP 子集的 20 日路径最高≥10% 命中率与「无条件随机 41.40%」
并列；但 A1&A2 是在 A3（创 20 日新高阳线）之上再加的条件，正确基准应是
「同一批 A3 触发、不加 A1/A2」的命中率。本脚本只算这个基准，不涉及 SL。

输出：00_fix/vcp_sl_a3_baseline.json
"""
import os
import sys
import json
import numpy as np
import pandas as pd
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import d50_fix_price_base as d50

MIN_T = 60
HHV_N = 20
H = 20


def scan_one(arg):
    mkt, sym, fp = arg
    try:
        m = d50.load_raw(mkt, sym, fp)
        if m is None or len(m) < MIN_T + H + 5:
            return None
        adj, _ = d50.build_adj(m)
        c, h, o = adj['c'], adj['h'], adj['o']
        n = len(c)
        hhv = pd.Series(h).rolling(HHV_N).max().to_numpy()
        fut = pd.Series(h).rolling(H).max().shift(-H).to_numpy()
        trig = np.flatnonzero((h >= hhv - 1e-9) & (c > o) &
                              np.isfinite(hhv) & np.isfinite(fut) &
                              (np.arange(n) >= MIN_T) &
                              (np.arange(n) + 61 <= n))
        if len(trig) == 0:
            return dict(stocks=1, bars=n, n=0, hit10=0, hit20=0, mfe_sum=0.0,
                        mfe_pos=0, ret_sum=0.0,
                        ep_n=0, ep_hit10=0, ep_mfe_sum=0.0)
        mfe = fut[trig] / c[trig] - 1.0
        ret = c[trig + H] / c[trig] - 1.0
        # 与 d76 的事件级口径一致：同股 20 日内只取第一次 A3
        keep, last = [], -10 ** 9
        for t in trig:
            if t - last > 20:
                keep.append(t)
                last = t
        ep = np.asarray(keep, dtype=int)
        ep_mfe = fut[ep] / c[ep] - 1.0
        return dict(stocks=1, bars=n, n=int(len(trig)),
                    hit10=int((mfe >= .10).sum()),
                    hit20=int((mfe >= .20).sum()),
                    mfe_sum=float(mfe.sum()),
                    mfe_pos=int((mfe > 0).sum()),
                    ret_sum=float(ret.sum()),
                    ep_n=int(len(ep)),
                    ep_hit10=int((ep_mfe >= .10).sum()),
                    ep_mfe_sum=float(ep_mfe.sum()))
    except Exception:
        return None


def main():
    files = d50.file_list()
    agg = dict(stocks=0, bars=0, n=0, hit10=0, hit20=0, mfe_sum=0.0,
               mfe_pos=0, ret_sum=0.0, ep_n=0, ep_hit10=0, ep_mfe_sum=0.0)
    with ThreadPoolExecutor(max_workers=4) as ex:
        for k, r in enumerate(ex.map(scan_one, files, chunksize=16), 1):
            if r is None:
                continue
            for key in agg:
                agg[key] += r[key]
            if k % 1000 == 0:
                print(f'[base] {k}/{len(files)} n={agg["n"]:,}', flush=True)
    out = dict(stocks=agg['stocks'], bars=agg['bars'], a3=agg['n'],
               hit20=round(100 * agg['hit10'] / max(1, agg['n']), 2),
               hit20_20=round(100 * agg['hit20'] / max(1, agg['n']), 2),
               mfe_mean=round(100 * agg['mfe_sum'] / max(1, agg['n']), 2),
               mfe_positive=round(100 * agg['mfe_pos'] / max(1, agg['n']), 2),
               ret20_mean=round(100 * agg['ret_sum'] / max(1, agg['n']), 2),
               episodes_20d=agg['ep_n'],
               episode_hit20=round(100 * agg['ep_hit10'] / max(1, agg['ep_n']), 2),
               episode_mfe_mean=round(100 * agg['ep_mfe_sum'] / max(1, agg['ep_n']), 2))
    fp = os.path.join(d50.OUT, 'vcp_sl_a3_baseline.json')
    with open(fp, 'w', encoding='utf-8') as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print('[base]', json.dumps(out, ensure_ascii=False))


if __name__ == '__main__':
    main()
