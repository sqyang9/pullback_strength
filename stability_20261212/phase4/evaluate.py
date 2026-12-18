from book import *
import json
def annual_info(p):
    return {str(y):q.net.sum() for y,q in p.groupby(p.buy.str[:4])}
def reduce_case(group,env,rank,style,slots,scenario,start,end):
    book=Book(group)
    raw,logs=book.walk(env,rank,style,slots,scenario,log=True)
    rec=records(raw)
    st,m=stats(rec,start,end)
    current=rec[rec.buy.between(start,end)]
    if len(current):
        st.update(annual_info(current))
        st['skip']=sum(current['fill']==0)
        st['n2025']=sum((current['fill']==1)&current.buy.str.startswith('2025'))
    return st,current,trace(logs),m
def attribution(d,env,rank='mix',style='H'):
    # Freeze the actual position history for the single-day choice comparison.
    bk=Book(d)
    r,l=bk.walk(env,rank,style,1,log=True)
    attempts=records(r)
    log=trace(l).set_index('id')
    vv=d.join(log[['eligible','free','gate','rank','decision']])
    active=vv[vv.decision.isin(['rank','attempt'])]
    x=active.groupby('buy').agg(n=('sym','size'),avg=('net_'+style,'mean'),nfill=('fill','sum'))
    a=attempts.join(x,on='buy')
    assert (a.eligible==a.n).all()
    a['lift']=a.net-a.avg*a.weight
    a['regime']=env
    a['ranker']=rank
    return a
def explain(d):
    allpairs=[];res=[]
    for e in ['joint','all','dense','up','prev']:
        for rank in RANKS:
            g=attribution(d,e,rank)
            allpairs.append(g)
            q=g[g.n>=2]
            u=q[~q.buy.str.startswith('2025')]
            by_month=q.groupby(q.buy.str[:7]).lift.sum().reindex(pd.period_range('2023-01','2026-07',freq='M').astype(str),fill_value=0)
            lo,hi=np.quantile(by_month.to_numpy()[blocks(len(by_month))].sum(1),[.025,.975])
            res.append(dict(env=e,ranker=rank,multi=len(q),pick=q.net.sum(),avg=q.avg.sum(),lift=q.lift.sum(),better=sum(q.lift>1e-10),
                        worse=sum(q.lift< -1e-10),ties=sum(abs(q.lift)<1e-10),ex25=u.lift.sum(),ex1=q.lift.sum()-q.lift.max(),ex25_1=u.lift.sum()-u.lift.max(),lo=lo,hi=hi))
    csv(pd.concat(allpairs),'matched_days');csv(res,'choice_lift')
    print('choice',pd.DataFrame(res).query("env=='joint'").round(3).to_string(index=False))
    sims=pd.read_csv(D/'random.csv');s=pd.read_csv(D/'summary.csv')
    rows=[]
    for k,g in sims.groupby(['env','k','style']):
        env,cap,style=k
        a=s[(s.env==env)&(s.k==cap)&(s['style']==style)&(s.ranker=='mix')].iloc[0]
        rows.append(dict(env=env,k=cap,style=style,mix=a.net,mix25=a.ex25,med=g.net.median(),p05=g.net.quantile(.05),p95=g.net.quantile(.95),
                      pctile=(g.net<a.net).mean(),med25=g.ex25.median(),pctile25=(g.ex25<a.ex25).mean(),trials=len(g)))
    print('random',pd.DataFrame(rows).query("env=='joint' and k==1").round(3).to_string(index=False))
    csv(rows,'vs_random')
def cross():
    f=read_plans()
    d=f[(f.source=='archive')&(f.buy<=STUDY_END)]
    explain(d)
    cases=[('joint','H',1),('joint','H',2),('joint','J',1),('up','H',1),('dense','H',1),('all','H',1),('either','H',1),('reserve','H',1)]
    tests=[];main=[];decisions=[];monthly=[]
    for env,style,k in cases:
        for tag,mode in [('archive','history'),('archive','ex25'),('archive','common'),('factor','common')]:
            group=f[(f.source==tag)&(f.buy<=STUDY_END)]
            start='2023-01-01'
            if mode=='common':
                start='2024-01-01'
                group=group[group.d0>=start]
            if mode=='ex25':group=group[~group.buy.str.startswith('2025')]
            for scenario in (['','slip_','late_'] if mode!='ex25' else ['']):
                st,a,l,m=reduce_case(group,env,'mix',style,k,scenario,start,STUDY_END)
                keyset=dict(source=tag,period=mode,scenario=scenario.strip('_') or 'normal',env=env,style=style,k=k)
                tests.append(dict(**keyset,**st))
                if mode=='history' and not scenario:
                    monthly.append(m.assign(**keyset))
                    main.append(a.assign(**keyset))
                    decisions.append(l.assign(**keyset))
    csv(tests,'replication');csv(pd.concat(main),'selected');csv(pd.concat(decisions),'decisions')
    csv(pd.concat(monthly),'periods')
    t=pd.DataFrame(tests)
    print(t[((t.env=='joint')&(t['style']=='H')&(t.k==1))|((t.period=='history')&(t.scenario=='normal'))][['source','period','scenario','env','style','k','n','win','median_days','empty','net','ex25','cost40','ex25day','lo','hi']].round(3).to_string(index=False))
def new_period():
    # Do not tune or change any gate or ranker using this interval.
    f=read_plans();stats_table=[];picks=[]
    for source,d in f.groupby('source'):
        span=d.deadline.iloc[0]
        for e in ['joint','up','all','dense','either','reserve']:
            for style in (['H','J'] if e=='joint' else ['H']):
                st,a,l,_=reduce_case(d,e,'mix',style,1,'','2026-08-01',span)
                ks=dict(source=source,env=e,style=style,cutoff=span,plans=sum(d.buy>STUDY_END),signal_days=d.loc[d.buy>STUDY_END,'buy'].nunique())
                picks.append(a.assign(**ks));stats_table.append(dict(**ks,**st))
    csv(stats_table,'holdout');csv(pd.concat(picks),'holdout_attempts')
    print(pd.DataFrame(stats_table).round(3)[['source','env','style','cutoff','plans','attempts','n','net','cost40']].to_string(index=False))
if __name__=='__main__':
    cross()
    new_period()
