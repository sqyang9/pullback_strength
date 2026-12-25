#!/usr/bin/env python3
import pandas as pd, numpy as np, os
BASE=os.path.dirname(os.path.abspath(__file__))
x=pd.read_csv(os.path.join(BASE,'platform_forming_panel_outcomes.csv.gz'),
              parse_dates=['date','t0_date'],low_memory=False)
x=x.rename(columns={'ret60_x':'ret60_pre','ret5_x':'ret5_pre','ret20_x':'ret20_pre',
                    'ret5_y':'fwd5','ret20_y':'fwd20','ret60_y':'fwd60'})
x=x[~x.already_conf.fillna(False)].copy()
for c in ['r_a60','r_b20','r_c60','r_d20']:
    x[c+'_net']=x[c]-0.003/x.entry_width
    x[c+'_net10']=x[c]-0.001/x.entry_width
x['year']=x.date.dt.year
# execution guard applied in stats: next-open width 2-9%, not limit-up open
def first(mask):
    q=x[mask].sort_values(['sym','t0','d'])
    return q.drop_duplicates(['sym','t0'],keep='first')
def clean(q):
    return q[q.entry_width.between(.02,.09)&~q.entry_limitup.fillna(False)].copy()
def stats(q,label,rows=None):
    q=clean(q)
    if len(q)==0:
        print(label,0); return q
    r=q.r_a60_net
    d=dict(label=label,n=len(q),mean=r.mean(),median=r.median(),win=(r>0).mean(),
           touch10=q.touch10_first.mean(),fwd20=q.fwd20.mean(),fwd20_med=q.fwd20.median(),
           hold=q.hold_a60.median(),trim=r.clip(r.quantile(.01),r.quantile(.99)).mean(),
           ex_top10=r.sort_values().iloc[:-10].mean() if len(r)>10 else np.nan,
           mean_b20=q.r_b20_net.mean(),mean_c60=q.r_c60_net.mean(),mean_d20=q.r_d20_net.mean(),
           win_b20=(q.r_b20_net>0).mean(),per_year=len(q)/max(1,q.year.nunique()))
    if rows is not None: rows.append(d)
    print(f"{label:48s} n={d['n']:6d} mean={d['mean']:+.3f} med={d['median']:+.3f} win={d['win']:.3f} "
          f"t10={d['touch10']:.3f} fwd20={d['fwd20']:+.4f} trim={d['trim']:+.3f} ex10={d['ex_top10']:+.3f} "
          f"b20={d['mean_b20']:+.3f} c60={d['mean_c60']:+.3f}")
    return q

if __name__=='__main__':
    rows=[]
    print('== width bands, first entry per anchor ==')
    for lo,hi in [(0,.01),(.01,.03),(.03,.04),(.04,.05),(.05,.06),(.04,.06),(.045,.055),(.03,.06),(.03,.08),(.06,.08),(.08,.10)]:
        stats(first(x.width.between(lo,hi,inclusive='left')),f'width {lo:.3f}-{hi:.3f}',rows)
    base=x.width.between(.04,.06,inclusive='left')
    print('\n== age ==')
    for age in [0,1,2,3,5,7,10,14]:
        stats(first(base&(x.age>=age)),f'4-6 age>={age}',rows)
    print('\n== pullback / zone / nmiss / survived ==')
    stats(first(base&x.below_close_t0),'4-6 below close_t0',rows)
    stats(first(base&~x.below_close_t0),'4-6 above close_t0',rows)
    stats(first(base&x.zone_nonempty),'4-6 zone nonempty',rows)
    stats(first(base&~x.zone_nonempty),'4-6 zone empty',rows)
    for m in [1,2,3,4,5]:
        stats(first(base&(x.n_miss<=m)),f'4-6 nmiss<={m}',rows)
    stats(first(base&(x.closes_below_before==0)),'4-6 never closed below pivot',rows)
    stats(first(base&(x.closes_below_before>0)),'4-6 had closed below pivot',rows)
    print('\n== vol/tr/atr thresholds (first day satisfying) ==')
    for col,ths in [('vol_r',[.6,.8,.95,1.2]),('tr_r',[.5,.7,.9,1.1]),('atr_r',[.7,.85,1.0])]:
        for th in ths:
            stats(first(base&(x[col]<=th)),f'4-6 {col}<={th}',rows)
    print('\n== box/ret60 ==')
    for th in [.2,.3,.4,.5]:
        stats(first(base&(x.box60<=th)),f'4-6 box60<={th}',rows)
    for th in [0,.1,.2,.3]:
        stats(first(base&(x.ret60_pre<=th)),f'4-6 ret60<={th}',rows)
    pd.DataFrame(rows).to_csv(os.path.join(BASE,'platform_forming_5pct_stats.csv'),index=False)
