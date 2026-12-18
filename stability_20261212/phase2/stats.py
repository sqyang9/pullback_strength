"""Session-clustered inference and paired contrasts on all original anchors."""
import pandas as pd
import numpy as np
from replay import HERE, RULES, SCENARIOS, END

def read(tag):
    o=pd.read_csv(HERE/(tag+'_orders.csv'),dtype={'sym':str})
    a=pd.read_csv(HERE/(tag+'_anchors.csv'),dtype={'sym':str})
    assert a.mature.all() and a.anchor.is_unique
    return o,a

def ratio(num,den):
    return num/den if den else np.nan

def bounds(data,date,val,risk,block=1):
    # Resample whole dates. For robustness also use circular three-calendar-month blocks.
    if block==1:
        g=data.groupby(date)[[val,risk]].sum()
    else:
        g=data.groupby(data[date].str[:7])[[val,risk]].sum()
        g=g.reindex(pd.period_range(g.index.min(),g.index.max(),freq='M').astype(str),fill_value=0.)
    totals=g.to_numpy()
    n=len(totals)
    rng=np.random.default_rng(20261212)
    samples=[]
    for _ in range(20):
        ix=rng.integers(0,n,size=(250,(n+block-1)//block))
        if block>1:
            ix=((ix[:,:,None]+np.arange(block))%n).reshape(250,-1)[:,:n]
        v=totals[ix].sum(axis=1)
        valid=v[:,1]>0
        samples.extend(v[valid,0]/v[valid,1])
    return np.quantile(samples,[.025,.975])

def streak(x):
    return int(np.max(np.diff(np.flatnonzero(np.r_[True,np.array(x)>=0,True]))-1))

def dd(x):
    path=np.r_[0,np.cumsum(x)]
    return np.max(np.maximum.accumulate(path)-path)

def totals(f):
    return dict(plans=len(f),days=f.buy.nunique(),n=f['fill'].sum(),units=f.used.sum(),
                net=f.net.sum(),capped=f.capped.sum(),raw_mean=ratio(f.net.sum(),f['fill'].sum()),
                capped_mean=ratio(f.capped.sum(),f.used.sum()),wins=(f.net>0).sum(),big=f.win3.sum(),
                big_units=(f.win3*f.used).sum(),cap_big=(f.capped>=3).sum())

def stats(f):
    m=totals(f)
    v=f[f['fill']==1].sort_values(['sell','sym','buy'])
    m['win_rate']=m['wins']/m['n']
    m['risk_share']=m['units']/m['n']
    m['unused']=1-m['units']/m['days']
    m['streak']=streak(v.net.to_numpy())
    m['worst_trade']=v.net.min()
    m['max_plans']=f.planned.max()
    m['max_fills']=f.groupby('buy')['fill'].sum().max()
    m['matched_dd_scale']=m['risk_share']
    m['matched_net']=m['net']*m['risk_share']
    for key,col,risk in [('raw','net','fill'),('cap','capped','used')]:
        m[key+'_lo'],m[key+'_hi']=bounds(f,'buy',col,risk)
        m[key+'_lo3'],m[key+'_hi3']=bounds(f,'buy',col,risk,3)
        year=f.groupby(f.buy.str[:4])[col].sum()
        m[key+'_years']=(year>0).sum()
        m[key+'_year_min']=year.min()
        exc=f[~f.buy.str.startswith('2025')]
        m[key+'_ex25']=ratio(exc[col].sum(),exc[risk].sum())
        m[key+'_sum_ex25']=exc[col].sum()
        m[key+'_cost40']=ratio((f.cost40*f[risk]).sum(),f[risk].sum())
        days=v.groupby('sell')[col].sum()
        m[key+'_exit_streak']=streak(days)
        m[key+'_dd']=dd(days)
        m[key+'_min_day']=days.min()
        m[key+'_max_month']=f.groupby(f.buy.str[:7])[col].sum().max()
        m[key+'_min_month']=f.groupby(f.buy.str[:7])[col].sum().min()
        contrib=v.groupby('buy')[col].sum().sort_values(ascending=False)
        m[key+'_ex3days']=contrib.iloc[3:].sum()
    m['matched_dd']=m['raw_dd']*m['risk_share']
    return m

def paired(a,g):
    out=[]
    p=a[['anchor','d1']].copy()
    for rule in RULES:
        x=g[g.rule==rule]
        assert x.anchor.is_unique
        for col in ('net','capped','fill'):
            p[rule+'_'+col]=p.anchor.map(x.set_index('anchor')[col]).fillna(0.)
    p['unit']=1
    for left,right in [('base5','base'),('combo5','base'),('combo5','base5')]:
        ll=p[left+'_net']
        rr=p[right+'_net']
        for col in ['net','capped']:
            p['diff']=p[left+'_'+col]-p[right+'_'+col]
            lo,hi=bounds(p,'d1','diff','unit')
            lo3,hi3=bounds(p,'d1','diff','unit',3)
            out.append(dict(left=left,right=right,mode=col,anchors=len(p),delta=p['diff'].mean(),
                            lo=lo,hi=hi,lo3=lo3,hi3=hi3,old_big=(rr>=3).sum(),
                            still_entered=((rr>=3)&(p[left+'_fill']==1)).sum(),
                            still_big=((rr>=3)&(ll>=3)).sum(),new_big=((rr<3)&(ll>=3)).sum()))
    return out

def analyze():
    reports={k:[] for k in ['summary','paired','annual','monthly','crowding','days']}
    for tag in ['archive','factor']:
        orders,anchors=read(tag)
        for start in (['2017','2023','2024'] if tag=='archive' else ['2024']):
            a=anchors[anchors.d1>=start]
            for scen in SCENARIOS:
                if scen=='hour' and start<'2023':continue
                meta=dict(source=tag,start=start,scenario=scen)
                g=orders[(orders.scenario==scen)&(orders.d1>=start)]
                for record in paired(a,g):
                    reports['paired'].append(dict(**meta,**record))
                for name,f in g.groupby('rule'):
                    cfg=dict(**meta,rule=name)
                    reports['summary'].append(dict(**cfg,anchors=len(a),**stats(f)))
                    for length,key in [(4,'annual'),(7,'monthly'),(10,'days')]:
                        for date,rows in f.groupby(f.buy.str[:length]):
                            reports[key].append(dict(**cfg,date=date,**totals(rows)))
                    for band,rows in f.groupby(f.planned.clip(upper=3)):
                        reports['crowding'].append(dict(**cfg,planned='3+' if band==3 else str(band),**totals(rows)))
    for key,records in reports.items():
        pd.DataFrame(records).to_csv(HERE/(key+'.csv'),index=False,float_format='%.10f')
    r=pd.DataFrame(reports['summary'])
    cols='source start scenario rule plans n units raw_mean capped_mean raw_ex25 cap_ex25 streak raw_dd matched_dd cap_dd big cap_big'.split()
    print(r.loc[~((r.source=='archive')&(r.start=='2024')),cols].round(3).to_string(index=False))

if __name__=='__main__':analyze()
