"""Read-only replay of the archived d50 study. Run from any directory."""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
import d50_fix_price_base as strategy


def replay(job):
    market, symbol, cutoff = job
    path = Path(strategy.RAW) / market / (symbol + '.parquet')
    frame = strategy.load_raw(market, symbol, path)
    frame = frame.loc[frame.d <= cutoff]
    adj, _ = strategy.build_adj(frame)
    dates = frame.d.to_numpy()
    c, h, l, o, vol = (adj[key] for key in ('c', 'h', 'l', 'o', 'v'))
    prev = np.r_[c[0], c[:-1]]
    tr = np.maximum.reduce([h-l, abs(h-prev), abs(l-prev)])
    tr[0] = h[0]-l[0]
    def mean(x, n):
        return pd.Series(x).rolling(n).mean().to_numpy()
    pivot = pd.Series(h).rolling(60).max().shift().to_numpy()
    compressed = ((vol <= .75*mean(vol, 20)) & (tr <= .70*mean(tr, 20))
                  & (mean(tr, 5) <= .85*mean(tr, 20)))
    jumps = (c/prev < .72) | (c/prev > 1.38)
    breaks = (c > pivot) & (prev <= np.roll(pivot, 1))
    rows = []
    for i in np.flatnonzero(breaks):
        if i < 62:
            continue
        p = pivot[i]
        js = np.arange(i+1, min(i+26, len(c)-20))
        if not len(js):
            continue
        width = (c[js]-p)/c[js]
        lows = np.minimum.accumulate(l[js])
        valid = compressed[js] & (lows >= p) & (lows < c[i]) & (width >= .03) & (width < .05)
        loose = js[valid]
        strict = js[valid & (c[js] < c[i])]
        if not len(strict):
            continue
        j = strict[0]
        if jumps[i-60:j+1].any():
            continue
        veto = jumps[j+1:i+86].any()
        entry = c[j]
        window = slice(j+1, j+61)
        opens, lows, highs, closes = (x[window] for x in (o, l, h, c))
        stop_days = np.flatnonzero(lows < p)
        fill = min(opens[stop_days[0]], p) if len(stop_days) else closes[-1]
        stop_r = (fill-entry)/(entry-p)
        trail_fill = closes[-1]
        peak = entry
        for op, low, close in zip(opens, lows, closes):
            stop = max(p, .85*peak)
            if low < stop:
                trail_fill = min(op, stop)
                break
            peak = max(peak, close)
        # Upper/lower bounds on target-before-stop for daily bars at original close entry.
        target = 1.10*entry
        win = np.flatnonzero(highs[:20] >= target)
        loss = np.flatnonzero(lows[:20] < p)
        first_win = win[0] if len(win) else 21
        first_loss = loss[0] if len(loss) else 21
        ambiguous = first_win == first_loss < 20 and p <= opens[first_win] < target
        won = first_win < first_loss or (first_win == first_loss < 20 and opens[first_win] >= target)
        next_width = (opens[0]-p)/opens[0]
        # Illustrative execution: buy at next open if in band, no exit on purchase
        # day, sell at next available open if the first day's low breaches P.
        open_entry = opens[0]
        sell = closes[-1]
        if lows[0] < p:
            sell = opens[1]
        else:
            peak = max(open_entry, closes[0])
            for op, low, close in zip(opens[1:], lows[1:], closes[1:]):
                stop = max(p, .85*peak)
                if low < stop:
                    sell = min(op, stop)
                    break
                peak = max(peak, close)
        in_band = .03 <= next_width < .05
        rows.append(dict(sym=symbol, d0=dates[i], d1=dates[j], later=bool(loose[0]!=j),
                         veto=bool(veto), mfe=highs[:20].max()/entry-1, r=stop_r,
                         trail=(trail_fill-entry)/(entry-p), bars=len(highs),
                         won=won, ambiguous=ambiguous, open_in_band=in_band,
                         open_r=(sell-open_entry)/(open_entry-p) if in_band else np.nan,
                         open_pct=sell/open_entry-1 if in_band else np.nan,
                         first_day_break=lows[0]<p, repeats=len(strict),
                         old_peak=h[i+1:j+1].max()/entry-1))
    return rows


def main():
    directory = ROOT/'00_fix'
    universe = pd.read_parquet(directory/'universe.parquet')
    archive = pd.read_parquet(directory/'signals_fixed.parquet').query('strict')
    market = {s:m for m,s,_ in strategy.file_list()}
    jobs = [(market[s], s, d) for s, d in zip(universe.sym, universe['last'])]
    with ProcessPoolExecutor(max_workers=6) as pool:
        data = pd.DataFrame(row for chunk in pool.map(replay, jobs, chunksize=24) for row in chunk)
    original = data.query('not veto and not later')
    joined = archive.merge(original, on=['sym','d0','d1'], validate='one_to_one')
    print('scanned, archived, reconstructed, matched:', len(jobs), len(archive), len(original), len(joined))
    print('future veto / strict follows loose', data.groupby(['veto','later']).size().to_dict())
    print('archived vs corrected', (joined.r-joined.r_stop).abs().gt(1e-6).sum(),
          joined.r_stop.mean(), joined.r.mean(), 'trailing diff', (joined.trail-joined.r_trail).abs().max(),
          'mfe diff', (joined.mfe20-joined.mfe).abs().max())
    print('archived per-event means', joined[['won','ambiguous','open_in_band','first_day_break']].mean().to_dict())
    print('archived partial 60', joined.bars.lt(60).sum(), 'full60 hit20pct',
          joined.loc[joined.bars.eq(60),'mfe60'].ge(.20).mean())
    print('archived multi valid days', joined.repeats.gt(1).sum(), 'peak high >=20% above entry', joined.old_peak.ge(.20).sum())
    for label, group in [('original', original), ('strict-first, as-of-signal', data)]:
        print(label, len(group), group.mfe.ge(.10).mean(), group.trail.mean(), group.r.mean())
    for label, group in [('all', joined), ('early', joined[joined.d0<'2017']),
                         ('late', joined[joined.d0>='2017'])]:
        g = group[group.open_in_band]
        print('next-open scenario', label, len(g), 'same group close R', g.trail.mean(),
              'open R', g.open_r.mean(), 'mean return', g.open_pct.mean(),
              'day1 break', g.first_day_break.mean(), 'median R', g.open_r.median())
    for fp in sorted((directory/'每日观察').glob('*/watch_*.json')):
        watch = json.loads(fp.read_text(encoding='utf-8'))
        symbols = [x['sym'] for x in watch['list']]
        print(fp.parent.name, 'rows/symbols', len(symbols),len(set(symbols)), 'top12 unique',len(set(symbols[:12])))


if __name__ == '__main__':
    main()
