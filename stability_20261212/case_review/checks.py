"""Cross-check all reports using just exported CSV files, including calendar effects."""
import csv, json
from collections import Counter
from pathlib import Path
from math import isclose
D=Path(__file__).resolve().parent
def read(n):
    with (D/(n+'.csv')).open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))
def total(rows,field='net'):
    return sum(float(r[field]) for r in rows)
def check(a,b):
    assert isclose(float(a),float(b),abs_tol=1e-6),(a,b)
t=read('trades')
g=read('pairs')
annual=read('distribution')
assert len(t)==1492 and len(g)==len(set(r['anchor'] for r in g))==1702
for r in t:
    assert 0.03<=float(r['width'])<0.05
    assert r['buy']<r['sell']
    check(r['net'],(float(r['exit'])-1.002*float(r['entry']))/(float(r['entry'])-float(r['stop'])))
by_year=[]
for name in ('base','base5'):
    u=[r for r in t if r['rule']==name]
    print(name,Counter(r['kind'] for r in u))
    for year in range(2017,2027):
        y=str(year)
        a=next(r for r in annual if r['rule']==name and r['year']==y)
        b=[r for r in u if r['buy'][:4]==y]
        e=[r for r in u if r['sell'][:4]==y]
        assert int(a['n'])==len(b)
        check(a['net'],total(b))
        check(a['exbest'],total(b)-max(float(r['net']) for r in b))
        by_year.append(dict(rule=name,year=year,buy_n=len(b),buy_R=round(total(b),8),sell_n=len(e),sell_R=round(total(e),8)))
    print('realized 2025',total([r for r in u if r['sell'][:4]=='2025']),'rest',total([r for r in u if r['sell'][:4]!='2025']))
    print('no May or July 25',total([r for r in u if r['buy'][:7] not in ('2025-05','2025-07')]))
    check(total(u),total(by_year[-10:],'sell_R'))
for v in read('by_entry_year'):
    check(v['diff'],sum(float(v[k]) for k in ('both','added','above','broken','other')))
    check(v['diff'],float(v['wait'])-float(v['original']))
with (D/'buy_vs_sell_year.csv').open('w',encoding='utf-8-sig',newline='') as f:
    out=csv.DictWriter(f,fieldnames=by_year[0])
    out.writeheader()
    out.writerows(by_year)
both=[r for r in g if r['group']=='两者成交']
assert len(both)==287 and sum(r['a_sell']==r['b_sell'] for r in both)==268
assert len([r for r in read('skipped_detail') if r['detail']=='有收涨日触及或超过上限'])==329
m=[r for r in g if float(r['a_net'])>=3]
assert len(m)==91 and sum(bool(r['b_buy']) for r in m)==36 and sum(float(r['b_net'])>=3 for r in m)==33
for k in ['a','b']:
    simulated=json.loads((D/'data.json').read_text(encoding='utf-8'))
    by_id={row['id']:row for row in simulated}
    for r in g:
        q=by_id[r['anchor']]
        tr=q[k]
        check(tr['r'],r[k+'_net'])
        if r[k+'_buy']:
            assert q['bars'][tr['b']][0]==r[k+'_buy'] and q['bars'][tr['e']][0]==r[k+'_sell']
print('PASS per-trade risk, prices, all years and aggregate decomposition, all case-to-chart links')
