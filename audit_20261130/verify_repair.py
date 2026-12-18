"""Read-only acceptance checks for the published history, watchlist and chart package."""
import argparse
import collections
import json
from pathlib import Path
import sys
import zipfile
import xml.etree.ElementTree as ET

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))
import d57_daily_watch as daily
from watch_rules import observation_state, price_band


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('day', help='published watch date')
    args = parser.parse_args()
    root = ROOT/'00_fix'
    version = root/(root/'history_current.txt').read_text(encoding='utf-8').strip()
    signals = pd.read_parquet(version/'signals_fixed.parquet')
    strict = signals[signals.strict]
    assert not strict.duplicated(['sym','d0']).any()
    assert strict.width.between(.03,.05,inclusive='left').all()
    assert strict.loc[strict.bars_avail<60,['mfe60','ret60','r_stop','r_trail']].isna().all().all()
    assert not (strict.target_first & strict.ambiguous).any()
    s = json.loads((version/'summary.json').read_text(encoding='utf-8'))['strict']
    assert s['n']==len(strict) and np.isclose(s['r_stop_mean'],strict.r_stop.mean(),atol=.00005)
    assert daily.verify([], '2026-11-06')['mismatch_n']==85
    assert price_band(8.68,8.89)[0] > price_band(8.68,8.89)[1]
    assert price_band(9.7,10.01)==(10.0,10.0)
    assert daily.next_workday('2026-09-30')=='2026-10-08'
    folder = root/'每日观察'/args.day
    report = json.loads(next(folder.glob('watch_*.json')).read_text(encoding='utf-8'))
    rows = report['list']
    assert report['total']==len(rows)
    assert report['symbol_count']==len({r['sym'] for r in rows})
    eligible = {}
    for row in rows:
        assert row['status']==observation_state(row)
        if row['status'] in ('当日首次确认','等待确认'):
            eligible.setdefault(row['sym'],row)
            assert row['price_band'][0] <= row['price_band'][1]
    assert report['eligible']==len(eligible)
    assert report['confirmed']==sum(r['status']=='当日首次确认' for r in eligible.values())
    with zipfile.ZipFile(next(folder.glob('*.docx'))) as doc:
        assert doc.testzip() is None
        xml = ET.fromstring(doc.read('word/document.xml'))
        prose = ''.join(xml.itertext())
        assert str(report['cut']) in prose
        pictures = [k for k in doc.namelist() if k.startswith('word/media/')]
        assert len(pictures)==min(12,len(eligible))
        for n in range(1,len(pictures)+1):
            assert (folder/'figs'/f'w{n}.png').read_bytes() in [doc.read(p) for p in pictures]
    print('PASS', version.name, len(strict), 'strict;', report['cut'], 'rows', len(rows),
          collections.Counter(r['status'] for r in rows), 'Word images',len(pictures))


if __name__=='__main__':
    main()
