"""Monthly cadence for completed trades across identical calendar windows."""
import csv
from statistics import median
from itertools import groupby
from pathlib import Path
D=Path(__file__).resolve().parent
def read(filename):
    with filename.open(encoding="utf-8-sig",newline="") as fp:
        return list(csv.DictReader(fp))
daily=read(D/"orders.csv")
old=read(D.parents[1]/"phase2/archive_orders.csv")
g={}
for r in daily:
    if r["fill"]=="1":
        g.setdefault((r["variant"],r["exit_mode"]),[]).append(r)
for r in old:
    if r["fill"]=="1" and r["scenario"]=="slip" and r["rule"] in ("base5","combo5") and r["d1"]>="2017":
        g.setdefault(("wait","base" if r["rule"]=="base5" else "combo"),[]).append(r)
def dry(months):
    span=max(([i for i,_ in rows] for ok,rows in groupby(enumerate(months),key=lambda row:row[1]==0) if ok),key=len,default=[])
    if not span:return 0,''
    return len(span),cal[span[0]]+'..'+cal[span[-1]]
all_rows=[];summary=[]
for start in (2017,2023):
    cal=[f'{y}-{m:02}' for y in range(start,2027) for m in range(1,13) if (y,m)<=(2026,7)]
    for (key,mode),v in g.items():
        months=[]
        for mth in cal:
            buys=[r for r in v if r['buy'][:7]==mth]
            sold=[r for r in v if r['sell'][:7]==mth]
            months.append(dict(variant=key,mode=mode,month=mth,entries=len(buys),entry_days=len({r['buy'] for r in buys}),
                eventual_winners=sum(float(r['net'])>0 for r in buys),completed=len(sold),wins=sum(float(r['net'])>0 for r in sold),completed_R=sum(float(r['net']) for r in sold)))
        if start==2017:all_rows.extend(months)
        a=[r['entries'] for r in months];h=[r['entry_days'] for r in months];b=[r['wins'] for r in months]
        streak,period=dry(b)
        summary.append(dict(start=start,variant=key,mode=mode,months=len(cal),entries=sum(a),median_entries=median(a),median_days=median(h),median_wins=median(b),no_entry=a.count(0),no_winner=b.count(0),longest_dry=streak,dry_months=period,positive_months=sum(r["completed_R"]>0 for r in months)))
        print(*summary[-1].values())
for filename,rows in [('cadence_monthly',all_rows),('cadence',summary)]:
    with (D/(filename+'.csv')).open('w',encoding='utf-8-sig',newline='') as fp:
        out=csv.DictWriter(fp,fieldnames=rows[0])
        out.writeheader();out.writerows(rows)
