# -*- coding: utf-8 -*-
"""同步真实后复权观察窗。旧同步日志仅供显式历史回滚使用。"""
import os
import sys
import glob
import json
import time
import shutil
import hashlib
import argparse
import datetime
import collections
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import d50_fix_price_base as d50  # noqa: E402

FIX = d50.OUT
LOG = os.path.join(FIX, 'hfq_sync_log.jsonl')
JUMP = 0.22              # 单日跳变阈值，与 d50.GAP 一致
QMIN, QMAX = 0.01, 1e5   # 后复权因子合理区间


def md5_file(p):
    h = hashlib.md5()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def content_hash(df):
    """DataFrame 内容指纹（与 parquet 编码无关，用于回滚后逐值校验）。"""
    h = hashlib.md5()
    for c in df.columns:
        h.update(c.encode('utf-8'))
        s = df[c]
        if pd.api.types.is_datetime64_any_dtype(s):
            h.update(np.ascontiguousarray(s.astype('int64').to_numpy()).tobytes())
        elif pd.api.types.is_numeric_dtype(s):
            h.update(np.ascontiguousarray(s.to_numpy()).tobytes())
        else:
            h.update('\x1f'.join(map(str, s.tolist())).encode('utf-8'))
    return h.hexdigest()


def pair_list():
    """只处理 d50 认可的股票代码 + 有 HFQ 文件的标的。"""
    out = []
    for mkt, sym, fp in d50.file_list():
        hp = os.path.join(d50.HFQ, mkt, sym + '.parquet')
        if os.path.exists(hp):
            out.append((mkt, sym, fp, hp))
    return out


def probe(arg):
    """只读体检：返回 raw/HFQ 最后日、缺口日期、后复权因子与跳变标记。"""
    mkt, sym, fp, hp = arg
    try:
        a = pd.read_parquet(fp, columns=['datetime', 'open', 'high', 'low', 'close', 'volume'])
        b = pd.read_parquet(hp)
        if not len(a) or not len(b):
            return dict(sym=sym, mkt=mkt, err='empty')
        a['d'] = pd.to_datetime(a['datetime']).dt.strftime('%Y-%m-%d')
        b['d'] = pd.to_datetime(b['date']).dt.strftime('%Y-%m-%d')
        raw_last, hfq_last = a['d'].iloc[-1], b['d'].iloc[-1]
        if raw_last <= hfq_last:
            return dict(sym=sym, mkt=mkt, raw_last=raw_last, hfq_last=hfq_last,
                        gap=0, q=None, jump=False, rows=len(b))
        base = a[a['d'] <= hfq_last]
        if base.empty:
            return dict(sym=sym, mkt=mkt, raw_last=raw_last, hfq_last=hfq_last,
                        gap=-1, q=None, jump=True, rows=len(b), err='no_common_day')
        c0 = float(base['close'].iloc[-1])
        hlast = float(b['close'].iloc[-1])
        q = hlast / c0 if c0 > 0 else np.nan
        # 数据源本身无效（例如 600180 东方财富后复权出现负价）→ 永久排除，不算待补
        invalid = (hlast <= 0) or (not np.isfinite(q)) or not (QMIN < q < QMAX)
        tail = a[a['d'] > hfq_last].reset_index(drop=True)
        # 疑似公司行动：任一缺口日相对前一根真实 K 线跳变超过阈值
        prev = c0
        jump = False
        for _, r in tail.iterrows():
            c = float(r['close'])
            if prev > 0 and abs(c / prev - 1) > JUMP:
                jump = True
                break
            prev = c
        return dict(sym=sym, mkt=mkt, raw_last=raw_last, hfq_last=hfq_last,
                    gap=len(tail), q=q, jump=jump, invalid=invalid, rows=len(b),
                    dates=tail['d'].tolist())
    except Exception as e:  # noqa: BLE001
        return dict(sym=sym, mkt=mkt, err=type(e).__name__ + ':' + str(e)[:80])


def adj_fingerprint(arg):
    """价格坐标指纹：load_raw -> 截到 cut -> build_adj，用于证明历史零变化。"""
    mkt, sym, fp, hp, cut = arg
    try:
        m = d50.load_raw(mkt, sym, fp)
        if m is None:
            return (f'{mkt}/{sym}', 'none')
        m = m[m['d'] <= cut].reset_index(drop=True)
        if len(m) < 2:
            return (f'{mkt}/{sym}', 'short')
        adj, acts = d50.build_adj(m)
        c = np.ascontiguousarray(adj['c'], dtype=np.float64)
        h = hashlib.md5(c.tobytes()).hexdigest()
        a = ';'.join('%d:%.6f' % (i, k) for i, k in acts)
        return (f'{mkt}/{sym}', '%d|%s|%s' % (len(c), h, a))
    except Exception as e:  # noqa: BLE001
        return (f'{mkt}/{sym}', 'ERR:' + type(e).__name__)


def run_probes(pairs, workers):
    with ProcessPoolExecutor(max_workers=workers) as ex:
        return list(ex.map(probe, pairs, chunksize=24))


def run_adjs(pairs, cut, workers):
    args = [(m, s, fp, hp, cut) for m, s, fp, hp in pairs]
    with ProcessPoolExecutor(max_workers=workers) as ex:
        return dict(ex.map(adj_fingerprint, args, chunksize=24))


def rollback(yes):
    if not os.path.exists(LOG):
        print('没有同步日志，无需回滚')
        return 0
    lines = [json.loads(x) for x in open(LOG, encoding='utf-8') if x.strip()]
    if not lines:
        print('日志为空')
        return 0
    rec = lines[-1]
    if rec.get('rolled_back'):
        print('最后一次同步已回滚过，无需重复')
        return 0
    print('准备回滚 %s 的同步（%d 个文件）' % (rec['ts'], len(rec['files'])))
    if not yes:
        print('未加 --yes，只预览不写回')
        return 0
    ok, bad = 0, []
    for f in rec['files']:
        if f.get('status') != 'ok':
            continue
        p = os.path.join(d50.HFQ, f['rel'].replace('/', os.sep))
        try:
            df = pd.read_parquet(p)
            if len(df) <= f['rows_before']:
                ok += 1
                continue
            cut = df.iloc[:f['rows_before']].reset_index(drop=True)
            if content_hash(cut) != f['content_hash_before']:
                bad.append((f['rel'], 'content_hash_mismatch'))
                continue
            cut.to_parquet(p, index=False)
            ok += 1
        except Exception as e:  # noqa: BLE001
            bad.append((f['rel'], type(e).__name__ + ':' + str(e)[:60]))
    # 追加一条回滚记录（不覆盖历史）
    with open(LOG, 'a', encoding='utf-8') as fh:
        fh.write(json.dumps(dict(ts=datetime.datetime.now().isoformat(timespec='seconds'),
                                 kind='rollback', of=rec['ts'], restored=ok,
                                 errors=bad, rolled_back=True),
                            ensure_ascii=False) + '\n')
    print('回滚完成：恢复 %d 个文件，失败 %d' % (ok, len(bad)))
    for x in bad[:10]:
        print('  ', x)
    return 1 if bad else 0


def main():
    if '--rollback' in sys.argv:
        return rollback('--yes' in sys.argv)
    from verified_hfq import main as sync_verified
    if '--verify-adj' in sys.argv:
        # The verified cache is independent of the historical dataset.
        sys.argv.remove('--verify-adj')
    return sync_verified()


if __name__ == '__main__':
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    raise SystemExit(main())
