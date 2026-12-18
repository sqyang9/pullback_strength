# -*- coding: utf-8 -*-
"""
d50 — 基础数据修复 + 形态重扫（最小目标版，2026-11-08）

用户目标（唯一出发点）：
    证明「突破前高 → 缩量收缩回踩 → 窄止损介入 → 后面有一定涨幅」
    作为主观交易的定量信号。不产出账户净值、不做实盘执行验收。

本脚本修复的审计问题（只限信号层，不越界）：
  1. 价格尺度：归档后复权满足 HFQ = a*原价 + b 且 b != 0，(E-P)/P 不是真实
     可成交价格比例。改用未复权原价 + 纯乘性公司行动因子，构造
         adj[i] = raw[i] / Π_{j in Actions, j>i} k_j
     adj 连续、纯乘性，且最新日 adj == 真实未复权价；所有百分比条件即实盘尺度。
  2. 首破锚点：昨日收盘应与「昨日之前的 60 根最高价」比较；旧代码与含昨日的
     60 根最高价比较（索引错位，23,046 → 16,375）。
  3. 回踩：旧口径只要求期间 low < close(T0)，425 题中 342 题 T1 收盘仍不低于
     突破收盘。主口径增加 close(T1) < close(T0)，宽松口径并列报告。
  4. 窄止损：3–5% 用 (E-P)/E 在真实尺度上计算。
  5. 除权/异常污染：窗口内残余 >38% 跳变（未识别公司行动 / 数据异常）剔除。
  6. 对照：同一 T0 追高买入 + 全市场随机起点无条件基准，避免只看绝对涨幅。
  7. 时间切分：2009–2016 / 2017–2026 两段并列，避免全区间选参。

输出目录：research/pullback_strength/00_fix/
"""
import os, glob, json, sys
import numpy as np
import pandas as pd
from concurrent.futures import ProcessPoolExecutor

BASE = r'E:\00_programing\A股数据'
RAW = os.path.join(BASE, 'kdata', 'parquet', 'day', 'none')
HFQ = os.path.join(BASE, 'research', 'pullback_strength', '01_data', 'stock_hfq')
VERIFIED = os.path.join(os.path.dirname(HFQ), 'verified_hfq')
OUT = os.path.join(BASE, 'research', 'pullback_strength', '00_fix')
os.makedirs(OUT, exist_ok=True)
CUT = '2026-11-06'

L, W, H = 60, 25, 60
VOLR, ATR5R, TRR = 0.75, 0.85, 0.70
MINW, MAXW = 0.03, 0.05
GAP, QJUMP = 0.22, 0.12          # 公司行动判据
NRAND = 40                       # 每只股票随机起点数（无条件基准）


def file_list():
    fs = []
    rules = [('SH', lambda s: s.startswith('6')),
             ('SZ', lambda s: s.startswith(('000', '001', '002', '003', '300', '301')))]
    for mkt, ok in rules:
        for fp in glob.glob(os.path.join(RAW, mkt, '*.parquet')):
            sym = os.path.basename(fp)[:-8]
            if ok(sym):
                fs.append((mkt, sym, fp))
    return sorted(fs)


def load_raw(mkt, sym, fp, *, verified=False):
    hp = os.path.join(VERIFIED if verified else HFQ, mkt, sym + '.parquet')
    if not os.path.exists(hp):
        return None
    a = pd.read_parquet(fp, columns=['datetime', 'open', 'high', 'low', 'close', 'volume'])
    b = pd.read_parquet(hp, columns=['date', 'close','factor'] if verified else ['date','close'])
    a['d'] = pd.to_datetime(a['datetime']).dt.strftime('%Y-%m-%d')
    b['d'] = pd.to_datetime(b['date']).dt.strftime('%Y-%m-%d')
    m = a[['d', 'open', 'high', 'low', 'close', 'volume']].merge(
        b[['d','close','factor'] if verified else ['d','close']], on='d', suffixes=('_raw', '_hfq'))
    m = m[(m.close_raw > 0) & (m.close_hfq > 0) &
          np.isfinite(m.close_raw) & np.isfinite(m.close_hfq)]
    m = m.drop_duplicates('d').sort_values('d').reset_index(drop=True)
    return m


def build_adj(m):
    """检测公司行动并构造纯乘性、定点前复权到最新日的价格坐标。"""
    c = m.close_raw.values.astype(float)
    h = m.close_hfq.values.astype(float)
    o = m.open.values.astype(float)
    hi = m.high.values.astype(float)
    lo = m.low.values.astype(float)
    v = m.volume.values.astype(float)
    n = len(c)
    if 'factor' in m:
        factor = m.factor.to_numpy(dtype=float)
        scale = factor/factor[-1]
        ix = np.flatnonzero(factor[1:] != factor[:-1])+1
        acts = [(int(i), float(factor[i]/factor[i-1])) for i in ix]
        return dict(o=o*scale,h=hi*scale,l=lo*scale,c=c*scale,v=v/scale), acts
    rr = c[1:] / np.maximum(c[:-1], 1e-9)
    rh = h[1:] / np.maximum(h[:-1], 1e-9)
    q = h / np.maximum(c, 1e-9)
    qr = q[1:] / np.maximum(q[:-1], 1e-9)
    kk = rh / np.maximum(rr, 1e-9)
    hit = ((rr < 1 - GAP) | (rr > 1 + GAP)) | \
          ((np.abs(qr - 1) > QJUMP) & (np.abs(rr - 1) < GAP))
    idx = np.where(hit)[0] + 1
    acts = []
    for i in idx:
        kv = float(kk[i - 1])
        if not (np.isfinite(kv) and 0.2 < kv < 8):
            continue
        if acts and i - acts[-1][0] <= 3:
            if abs(kv - 1) > abs(acts[-1][1] - 1):
                acts[-1] = (int(i), kv)
        else:
            acts.append((int(i), kv))
    f = np.ones(n)
    for i, kv in acts:
        f[i] = kv
    g = np.cumprod(f[::-1])[::-1]           # g[i] = Π_{j>=i} f[j]
    cum = np.empty(n)
    cum[:-1] = g[1:]                        # cum[i] = Π_{j>i} f[j]
    cum[-1] = 1.0
    adj = dict(o=o / cum, h=hi / cum, l=lo / cum, c=c / cum, v=v * cum)
    return adj, acts


def scan_one(arg):
    mkt, sym, fp = arg[:3]
    try:
        m = load_raw(mkt, sym, fp)
        if m is not None:
            m = m[m.d <= (arg[3] if len(arg) > 3 else CUT)]
        if m is None or len(m) < L + 30:
            return None
        adj, acts = build_adj(m)
        c, h, l, o, v = adj['c'], adj['h'], adj['l'], adj['o'], adj['v']
        d = m['d'].to_numpy()
        n = len(c)
        if not (np.all(np.isfinite(c)) and np.all(c > 0)):
            return None
        rad = c[1:] / np.maximum(c[:-1], 1e-9)
        badjump = np.zeros(n, bool)
        badjump[1:] = (rad < 0.72) | (rad > 1.38)
        badcum = np.concatenate([[0], np.cumsum(badjump.astype(np.int32))])

        rmax = pd.Series(h).rolling(L).max().to_numpy()
        prior_high = np.full(n, np.nan)
        prior_high[L:] = rmax[L - 1:-1]      # prior_high[i] = max(h[i-L..i-1])
        pc = c[:-1]
        tr = np.empty(n)
        tr[0] = h[0] - l[0]
        tr[1:] = np.maximum(h[1:] - l[1:],
                            np.maximum(np.abs(h[1:] - pc), np.abs(l[1:] - pc)))
        atr20 = pd.Series(tr).rolling(20).mean().to_numpy()
        atr5 = pd.Series(tr).rolling(5).mean().to_numpy()
        vol20 = pd.Series(v).rolling(20).mean().to_numpy()
        box_lo = pd.Series(l).rolling(L).min().to_numpy()

        breakout = np.zeros(n, bool)
        breakout[L + 2:] = (c[L + 2:] > prior_high[L + 2:]) & \
                           (c[L + 1:-1] <= prior_high[L + 1:-1])

        evs, watch = [], []

        for i in np.flatnonzero(breakout):
            P = prior_high[i]
            if not np.isfinite(P) or P <= 0:
                continue
            first_loose = True
            end = min(i + W, n - 1)
            for j in range(i + 1, end + 1):
                if badcum[j+1] != badcum[i-L] or l[j] < P:
                    break
                if l[i + 1:j + 1].min() >= c[i]:
                    continue
                if c[j] <= P:
                    continue
                if not (np.isfinite(vol20[j]) and np.isfinite(atr20[j]) and
                        np.isfinite(atr5[j]) and atr20[j] > 0):
                    continue
                if v[j] > VOLR * vol20[j]:
                    continue
                if tr[j] > TRR * atr20[j] or atr5[j] > ATR5R * atr20[j]:
                    continue
                E = c[j]
                width = (E - P) / E
                if not (MINW <= width < MAXW):
                    continue
                strict = bool(c[j] < c[i])
                if not first_loose and not strict:
                    continue
                box = (rmax[i - 1] - box_lo[i - 1]) / box_lo[i - 1] \
                    if np.isfinite(box_lo[i - 1]) and box_lo[i - 1] > 0 else np.nan
                hh, ll, cc, oo = h[j + 1:j + 1 + H], l[j + 1:j + 1 + H], \
                                 c[j + 1:j + 1 + H], o[j + 1:j + 1 + H]
                if len(hh) < 20:
                    break
                rs = E - P
                mfe20 = hh[:20].max() / E - 1
                mfe60 = hh.max() / E - 1 if len(hh) == H else np.nan
                ret20 = cc[19] / E - 1 if len(cc) >= 20 else np.nan
                ret60 = cc[-1] / E - 1 if len(cc) == H else np.nan
                # 固定止损 P
                r_stop, r_trail, hold, exittype = np.nan, np.nan, len(ll), 'time'
                wm = E
                for k in range(len(ll)):
                    st = max(P, wm * 0.85)
                    if ll[k] < st:
                        px = oo[k] if oo[k] < st else st
                        r_trail, hold, exittype = (px - E) / rs, k + 1, 'trail'
                        break
                    wm = max(wm, cc[k])
                stop_days = np.flatnonzero(ll < P)
                fixed_px = min(oo[stop_days[0]], P) if len(stop_days) else cc[-1]
                r_stop = (fixed_px - E) / rs
                wins = np.flatnonzero(hh[:20] >= 1.10 * E)
                losses = np.flatnonzero(ll[:20] < P)
                win = int(wins[0]) if len(wins) else 21
                loss = int(losses[0]) if len(losses) else 21
                target_first = win < loss or (win == loss < 20 and oo[win] >= 1.10*E)
                ambiguous = win == loss < 20 and P <= oo[win] < 1.10*E
                if np.isnan(r_trail):
                    r_trail = (cc[-1] - E) / rs
                # 追高对照：同一 T0 收盘买入
                ch = h[i + 1:i + 1 + H]
                cc0 = c[i + 1:i + 1 + H]
                chase_mfe20 = ch[:20].max() / c[i] - 1 if len(ch) >= 20 else np.nan
                chase_mfe60 = ch.max() / c[i] - 1 if len(ch) == H else np.nan
                chase_ret20 = cc0[19] / c[i] - 1 if len(cc0) >= 20 else np.nan
                evs.append(dict(
                    sym=sym, mkt=mkt, d0=d[i], d1=d[j], pivot=float(P),
                    entry=float(E), close_t0=float(c[i]), width=float(width),
                    days_wait=int(j - i), strict=strict, first_loose=first_loose,
                    target_first=bool(target_first), ambiguous=bool(ambiguous),
                    vol_ratio=float(v[j] / vol20[j]), tr_ratio=float(tr[j] / atr20[j]),
                    atr5_ratio=float(atr5[j] / atr20[j]),
                    box60=float(box) if np.isfinite(box) else np.nan,
                    width_atr=float((E - P) / atr20[j]) if np.isfinite(atr20[j]) else np.nan,
                    mfe20=float(mfe20), mfe60=float(mfe60),
                    ret20=float(ret20), ret60=float(ret60),
                    r_stop=float(r_stop) if len(hh)==H else np.nan,
                    r_trail=float(r_trail) if len(hh)==H else np.nan,
                    hold=int(hold), exit=exittype, bars_avail=int(len(hh)),
                    chase_mfe20=float(chase_mfe20) if np.isfinite(chase_mfe20) else np.nan,
                    chase_mfe60=float(chase_mfe60) if np.isfinite(chase_mfe60) else np.nan,
                    chase_ret20=float(chase_ret20) if np.isfinite(chase_ret20) else np.nan,
                    act_in_window=int(badcum[min(n - 1, j + H) + 1] - badcum[max(0, i - L)])))
                first_loose = False
                if strict:
                    break

        # 无条件基准：随机起点
        rng = np.random.default_rng(int(sym) if sym.isdigit() else 7)
        base = []
        if n > L + H + 30:
            for _ in range(NRAND):
                j = int(rng.integers(L + 20, n - H - 1))
                E = c[j]
                hh = h[j + 1:j + 1 + H]
                cc = c[j + 1:j + 1 + H]
                base.append((sym, d[j], hh[:20].max() / E - 1, hh.max() / E - 1,
                             cc[19] / E - 1, cc[-1] / E - 1))
        # 11/9 候选：数据截止到 CUT，且最近 25 日内有突破、未破前高
        if d[-1] == CUT:
            # 至少给 T1 留一根 K 线，避免 l[i+1:] 为空
            for i in range(max(L + 2, n - 26), n - 1):
                P = prior_high[i]
                if not np.isfinite(P) or P <= 0 or c[i] <= P:
                    continue
                if c[i - 1] > prior_high[i - 1]:
                    continue                         # 非首破
                if l[i + 1:].min() < P:
                    continue                         # 已破前高，结构作废
                j = n - 1
                E = c[j]
                width = (E - P) / E
                cond = dict(
                    pull=bool(l[i + 1:j + 1].min() < c[i]),
                    above=bool(E > P),
                    vol=bool(v[j] <= VOLR * vol20[j]),
                    tr=bool(tr[j] <= TRR * atr20[j]),
                    atr5=bool(atr5[j] <= ATR5R * atr20[j]),
                    width=bool(MINW <= width < MAXW),
                    strict=bool(E < c[i]))
                ok = all(cond.values())
                watch.append(dict(
                    sym=sym, mkt=mkt, d0=d[i], d1=d[j], pivot=float(P),
                    entry=float(E), close_t0=float(c[i]), width=float(width),
                    days_wait=int(j - i), ok=ok, cond=json.dumps(cond),
                    vol_ratio=float(v[j] / vol20[j]) if np.isfinite(vol20[j]) else np.nan,
                    tr_ratio=float(tr[j] / atr20[j]) if np.isfinite(atr20[j]) else np.nan,
                    atr5_ratio=float(atr5[j] / atr20[j]) if np.isfinite(atr20[j]) else np.nan,
                    box60=float((rmax[i - 1] - box_lo[i - 1]) / box_lo[i - 1])
                    if np.isfinite(box_lo[i - 1]) and box_lo[i - 1] > 0 else np.nan,
                    bars=json.dumps([[d[t], round(float(o[t]), 3), round(float(h[t]), 3),
                                      round(float(l[t]), 3), round(float(c[t]), 3),
                                      round(float(v[t]), 0)] for t in range(max(0, n - 90), n)])))

        acts_out = [dict(sym=sym, mkt=mkt, d=d[i], k=float(kv),
                         raw_prev=float(m.close_raw.iloc[i - 1]),
                         raw=float(m.close_raw.iloc[i])) for i, kv in acts]
        return dict(events=evs, base=base, actions=acts_out, watch=watch,
                    sym=sym, rows=n, last=d[-1])
    except Exception as e:
        return dict(error='%s %s: %s' % (sym, type(e).__name__, e))


def main():
    import tempfile, subprocess
    from pathlib import Path
    frozen = pd.read_parquet(os.path.join(OUT, 'universe.parquet')).set_index('sym')['last']
    fs = [(m,s,p,frozen[s]) for m,s,p in file_list() if s in frozen]
    if len(fs) != len(frozen):
        raise RuntimeError('历史股票池缺少原始行情')
    print('股票文件 %d 只' % len(fs), flush=True)
    evs, base, acts, watch, meta, errs = [], [], [], [], [], []
    with ProcessPoolExecutor(max_workers=8) as ex:
        for k, r in enumerate(ex.map(scan_one, fs, chunksize=32), 1):
            if r is None:
                continue
            if 'error' in r:
                errs.append(r['error'])
                continue
            evs.extend(r['events'])
            base.extend(r['base'])
            acts.extend(r['actions'])
            watch.extend(r['watch'])
            meta.append((r['sym'], r['rows'], r['last']))
            if k % 1000 == 0:
                print('  %d/%d  事件 %d' % (k, len(fs), len(evs)), flush=True)
    if errs or len(meta) != len(frozen):
        raise RuntimeError(f'历史重扫不完整 {len(meta)} / {len(frozen)}；{errs[:5]}')
    stage = tempfile.mkdtemp(prefix='history_v4_', dir=OUT)
    df = pd.DataFrame(evs)
    bd = pd.DataFrame(base, columns=['sym', 'date', 'mfe20', 'mfe60', 'ret20', 'ret60'])
    ad = pd.DataFrame(acts)
    wd = pd.DataFrame(watch)
    df.to_parquet(os.path.join(stage, 'signals_fixed.parquet'), index=False)
    bd.to_parquet(os.path.join(stage, 'baseline_random.parquet'), index=False)
    ad.to_parquet(os.path.join(stage, 'corporate_actions.parquet'), index=False)
    if len(wd):
        wd.to_parquet(os.path.join(stage, 'watch_1109.parquet'), index=False)
    md = pd.DataFrame(meta, columns=['sym', 'rows', 'last'])
    md.to_parquet(os.path.join(stage, 'universe.parquet'), index=False)

    rep = dict(
        stocks=len(meta), stocks_to_cut=int((md['last'] == CUT).sum()),
        actions=int(len(ad)), signals=int(len(df)),
        signals_strict=int(df.strict.sum()) if len(df) else 0,
        baseline_rows=int(len(bd)), watch_rows=int(len(wd)),
        watch_confirmed=int(wd.ok.sum()) if len(wd) else 0,
        errors=errs[:20], error_count=len(errs))
    with open(os.path.join(stage, 'fix_report.json'), 'w', encoding='utf-8') as f:
        json.dump(rep, f, ensure_ascii=False, indent=2)
    subprocess.run([sys.executable, os.path.join(os.path.dirname(__file__), 'd51_validate_signal.py'), stage], check=True)
    pointer = Path(stage)/'current.tmp'
    pointer.write_text(os.path.basename(stage), encoding='utf-8')
    os.replace(pointer, Path(OUT)/'history_current.txt')
    print(json.dumps(rep, ensure_ascii=False, indent=2), flush=True)


if __name__ == '__main__':
    main()
