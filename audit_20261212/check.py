"""Run with project Python. Only writes audit outputs beside this file."""
import sys, json, zipfile
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import pandas as pd
import numpy as np

out = Path(__file__).resolve().parent
sys.path.insert(0, str(out.parent / 'src'))
import d50_fix_price_base as model


def scan(arg):
    mkt, sym, fp, cut = arg
    r = model.scan_one(arg)
    assert r and 'error' not in r, (sym, r)
    trades = []
    strict = [e for e in r['events'] if e['strict'] and e['bars_avail'] == 60]
    if strict:
        m = model.load_raw(mkt, sym, fp)
        m = m[m.d <= cut].reset_index(drop=True)
        adj, _ = model.build_adj(m)
        for e in strict:
            j = m.index[m.d == e['d1']][0] + 1
            o, l, c = [adj[k][j:j+60] for k in ('o','l','c')]
            p, buy = e['pivot'], o[0]
            if not (0.03 <= (buy-p)/buy < .05 and buy < e['close_t0']):
                continue
            # No sale on entry day. If stop breached then, exit at next open.
            px, day = c[-1], 60
            if l[0] < p:
                px, day = o[1], 2
            else:
                peak = max(buy, c[0])
                for k in range(1, 60):
                    stop = max(p, peak*.85)
                    if l[k] < stop:
                        px, day = min(o[k], stop), k+1
                        break
                    peak = max(peak, c[k])
            trades.append(dict(sym=sym,d0=e['d0'],d1=e['d1'],buy_date=m.d[j],hold=day,
                               orig=e['r_trail'],entry_day_break=l[0]<p,
                               gross=(px-buy)/(buy-p),net=(px-buy-.002*buy)/(buy-p)))
    return r['events'], r['base'], trades


def main():
    f = Path(model.OUT)
    current = f / (f/'history_current.txt').read_text(encoding='utf8').strip()
    a, b = [p/'2026-12-14' for p in (f/'每日观察',out/'replay')]
    name = 'watch_2026-12-11.json'
    assert (a/name).read_bytes() == (b/name).read_bytes()
    with zipfile.ZipFile(next(a.glob('*.docx'))) as z:
        assert z.testzip() is None
        assert sorted(z.read(k) for k in z.namelist() if k.startswith('word/media/')) == sorted(p.read_bytes() for p in (b/'figs').glob('*.png'))
    print('Daily JSON, DOCX images match', flush=True)
    frozen = pd.read_parquet(f/'universe.parquet').set_index('sym')['last']
    args = [(m,s,p,frozen[s]) for m,s,p in model.file_list() if s in frozen]
    assert len(args) == len(frozen)
    events, base, trades = [], [], []
    with ProcessPoolExecutor(6) as ex:
        for i,(ev,bs,ts) in enumerate(ex.map(scan,args,chunksize=12),1):
            events.extend(ev)
            base.extend(bs)
            trades.extend(ts)
            if i%1000==0:
                print(i, flush=True)
    ev = pd.DataFrame(events)
    bs = pd.DataFrame(base,columns=['sym','date','mfe20','mfe60','ret20','ret60'])
    t = pd.DataFrame(trades)
    t.to_csv(out/'open_test.csv', index=False)
    for data, filename in [(ev,'signals_fixed'),(bs,'baseline_random')]:
        ref = pd.read_parquet(current/(filename+'.parquet'))
        pd.testing.assert_frame_equal(data,ref,check_exact=False,atol=1e-10,rtol=1e-10)
        print(len(data),filename,'match')
    s = ev[ev.strict].copy()
    s.to_csv(out/'strict.csv',index=False)
    print(len(args),len(s),len(bs),s.d0.min(),s.d0.max())
    for label,lo,hi in [('all','0','3'),('early','0','2017'),('recent','2017','3'),('2021+','2021','3')]:
        x = s[(s.d0>=lo)&(s.d0<hi)]
        y = t[(t.d0>=lo)&(t.d0<hi)]
        print(label,len(x),x.r_trail.describe().to_dict(),x.r_stop.mean(),x.target_first.mean(),x.mfe20.ge(.10).mean())
        print(len(y),y.mean(numeric_only=True).to_dict(), y.net.gt(0).mean())
    print(s.groupby(s.d0.str[:4]).r_trail.agg(['size','count','mean','median']))
    print('random',bs.mfe20.ge(.1).mean(),bs.mfe60.ge(.2).mean())
    (out/'baseline.json').write_text(json.dumps(dict(n=len(bs),hit5=bs.mfe20.ge(.05).mean(),hit10=bs.mfe20.ge(.1).mean(),hit20=bs.mfe60.ge(.2).mean())),encoding='utf8')


if __name__ == '__main__':
    main()
