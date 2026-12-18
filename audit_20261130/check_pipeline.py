"""Read-only probes for the runtime audit. Optional --probe-source fetches three equities into memory."""
import collections
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))
import d50_fix_price_base as d50
import d57_daily_watch as d57


def main():
    directory = ROOT/'00_fix'
    universe = pd.read_parquet(directory/'universe.parquet')
    try:
        print('d50 original end-of-run count:', (universe.last == d50.CUT).sum())
    except AttributeError as err:
        print('d50 end-of-run error:', repr(err))
    print('column-access count:', (universe['last'] == d50.CUT).sum())
    print('empty-list verification:', d57.verify([], '2026-11-06'))
    sample = next(arg for arg in d50.file_list() if arg[1]=='603728')
    for cutoff in ['2026-11-06','2026-11-13','2026-11-30']:
        result = d57.scan_watch_one((*sample, cutoff))
        print('603728 at CUT', cutoff, 'eligible', result['updated'], 'rows', len(result['rows']))
    coverage = collections.defaultdict(set)
    for line in (directory/'hfq_sync_log.jsonl').read_text(encoding='utf-8').splitlines():
        rec = json.loads(line)
        if rec['kind']=='sync':
            for f in rec['files']:
                coverage[f['rel']].update(f['added_dates'])
    print('logged unique synthetic dates (sync operations only, before considering any rollbacks)',
          collections.Counter(map(len,coverage.values())))
    for fp in sorted((directory/'每日观察').glob('*/watch_*.json')):
        watch = json.loads(fp.read_text(encoding='utf-8'))
        rows = watch['list']
        impossible = [x['pivot']/.97 >= x['close_t0'] for x in rows]
        expired = sum(x['days_wait']>=25 and not x['ok'] for x in rows)
        print('watch feasibility', watch['as_of'], len(rows), sum(impossible),
              'top 12 impossible', sum(impossible[:12]), 'expired while pending', expired)
    if '--probe-source' in sys.argv:
        from d02_fetch_adjust import fetch
        for market, code in [('SH','603728'),('SH','600000'),('SZ','000001')]:
            _, _, data, status = fetch(code, market, retry=1)
            print('online d02 probe', code, status, 'last', data.date.max() if data is not None else None)


if __name__ == '__main__':
    main()
