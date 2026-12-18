"""Fetch authentic HFQ tails into a separate cache. Never modify the source archive."""
import argparse
import collections
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import tempfile
import urllib.request
import time

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

import d50_fix_price_base as d50



def last_raw(item):
    table = pq.ParquetFile(item[2])
    series = table.read_row_group(table.num_row_groups-1, columns=['datetime']).to_pandas()['datetime']
    return pd.Timestamp(series.max()).strftime('%Y-%m-%d')


def factor_window(market, sym, raw_path, cut):
    key = market.lower()+sym
    url = 'https://finance.sina.com.cn/realstock/company/'+key+'/hfq.js'
    for attempt in range(3):
        try:
            with urllib.request.urlopen(url, timeout=12) as response:
                body = response.read().decode('utf-8')
            break
        except OSError:
            if attempt == 2:
                raise
            time.sleep(1+attempt)
    variable, separator, payload = body.partition('=')
    if not separator or variable.strip() != 'var '+key+'hfq':
        raise ValueError('factor response symbol mismatch')
    report, _ = json.JSONDecoder().raw_decode(payload.lstrip())
    rows = report['data']
    if len(rows) != int(report['total']) or not rows:
        raise ValueError('incomplete factor history')
    if any(set(row) != {'d','f'} for row in rows):
        raise ValueError('unexpected factor schema')
    factors = pd.Series([float(row['f']) for row in rows],
                        index=pd.to_datetime([row['d'] for row in rows])).sort_index()
    if not np.isfinite(factors).all() or (factors <= 0).any() or factors.index.has_duplicates:
        raise ValueError('invalid adjustment factors')
    raw = pd.read_parquet(raw_path, columns=['datetime','open','high','low','close'])
    raw = raw.rename(columns={'datetime':'date'}).sort_values('date')
    raw['date'] = pd.to_datetime(raw.date).dt.normalize()
    raw = raw[raw.date <= pd.Timestamp(cut)].tail(800).copy()
    raw['factor'] = factors.reindex(raw.date, method='ffill').to_numpy()
    if raw.factor.isna().any():
        raise ValueError('no factor covering first bar')
    for field in ['open','high','low','close']:
        raw[field] = raw[field]*raw.factor
    return raw


def sync_stock(item, cut, check):
    market, sym, raw_path = item
    path = Path(d50.VERIFIED)/market/(sym+'.parquet')
    try:
        if path.exists():
            meta = pq.read_metadata(path).metadata or {}
            if meta.get(b'verified_cut', b'').decode() == cut and meta.get(b'source') == b'sina_factor' and path.stat().st_mtime_ns >= os.stat(raw_path).st_mtime_ns:
                return 'cached', sym
        if check:
            return 'pending', sym
        new = factor_window(market, sym, raw_path, cut)
        source = 'sina_factor'
        if new.date.duplicated().any() or not new.date.is_monotonic_increasing:
            return 'invalid_dates', sym
        if new.date.max() != pd.Timestamp(cut):
            return 'source_stale', sym
        ohlc = new[['open','high','low','close']]
        if (not np.isfinite(ohlc).all().all() or (ohlc <= 0).any().any()
                or (new.high < ohlc.max(axis=1)).any() or (new.low > ohlc.min(axis=1)).any()):
            return 'invalid_prices', sym
        import pyarrow as pa
        table = pa.Table.from_pandas(new, preserve_index=False)
        table = table.replace_schema_metadata({**(table.schema.metadata or {}), b'verified_cut': cut.encode(), b'source': source.encode()})
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=path.parent, suffix='.partial', delete=False) as f:
            tmp = f.name
        try:
            pq.write_table(table, tmp)
            os.replace(tmp, path)
        finally:
            Path(tmp).unlink(missing_ok=True)
        return 'fetched', sym
    except Exception as exc:
        return type(exc).__name__+':'+str(exc)[:120], sym


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--check-only', action='store_true')
    args = parser.parse_args()
    files = d50.file_list()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        dates = list(pool.map(last_raw, files))
        cut = collections.Counter(dates).most_common(1)[0][0]
        active = [f for f, date in zip(files, dates) if date == cut]
        counts = collections.Counter()
        excluded = {}
        for i, (status, sym) in enumerate(pool.map(lambda f: sync_stock(f, cut, args.check_only), active), 1):
            counts[status] += 1
            if status not in ('cached','fetched'):
                excluded[sym] = status
            if i % 500 == 0:
                print(cut, i, dict(counts), flush=True)
    summary = dict(cut=cut, active=len(active), valid=len(active)-len(excluded),
                   counts=dict(counts), excluded=excluded)
    print(cut, 'validated', summary['valid'], '/', len(active), dict(counts), flush=True)
    if not args.check_only:
        target = Path(d50.OUT)/'verified_hfq_status.json'
        with tempfile.NamedTemporaryFile(dir=target.parent, mode='w', encoding='utf-8', delete=False) as fp:
            json.dump(summary, fp, ensure_ascii=False, indent=1)
        os.replace(fp.name, target)
    return 0 if summary['valid'] >= .80*len(active) else 2


if __name__ == '__main__':
    raise SystemExit(main())
