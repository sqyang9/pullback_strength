from robust import *
C={'ref':dict(allocation='reserve',pool='base',mode='H'),'four':settings(0,alloc='four'),
   'steady':settings(2),'active':dict(settings(2),threshold=4),'spread':dict(settings(6),threshold=3)}
def full():
    out=[];curves=[];orders=[];fills=[];months=[];extra=[];tail=[]
    for name,kw in C.items():
        for tag,start in [('archive','2023-01-01'),('archive','2024-01-01'),('factor','2024-01-01')]:
            for time in TIMES:
                info=dict(label=name,tag=tag,start=start,time=time)
                t,z,a,b=measured(kw,time,tag,start)
                assert (a.sell>a.buy).all() and (a.risk<=4).all() and a.groupby('buy').weight.sum().max()<=1
                assert not a.duplicated(['buy','sym']).any()
                assert (a.sort_values(['sym','buy']).groupby('sym').sell.shift().fillna('')<a.sort_values(['sym','buy']).buy).all()
                assert np.isclose(z.nav.iloc[-1],a[a.sell<=END].net.sum()+sum(
                    r.weight*paths[r.id,time,kw['mode']]['series'][sum(d<=END for d in dates[r.id])-1] for r in a[a.sell>END].itertuples()))
                ix=a.nlargest(3,'net')
                topday=a.groupby('buy').net.sum().idxmax()
                no25=set(F[F.buy.str.startswith('2025')].buy)
                for kind,skip in [('day',{topday}),('three',set(ix.buy)),('year',no25),('both',no25|{topday})]:
                    v=sim(tag,start,END,time=time,excluded=skip,**kw)[0]
                    t[kind+'_net']=v.net.sum();t[kind+'_stress']=v.stress.sum()
                t['exsym']=a.net.sum()-a.groupby('sym').net.sum().max()
                t['ongoing']=sum(a.sell>END)
                t['empty_days']=max(np.diff(np.r_[-1,np.flatnonzero(z.date.isin(a.buy)),len(z)]))-1
                t['median_n']=a.groupby(a.buy.str[:7]).size().reindex(z.date.str[:7].unique(),fill_value=0).median()
                t['stagnant_n']=sum((a.buy>t['peak'])&(a.buy<t['recovery']))
                t['pct_best']=t['best']/t['net'] if t['net']>0 else np.nan
                out.append(dict(**info,**t))
                if start=='2023-01-01':
                    curves.append(z.assign(**info));orders.append(b.assign(**info))
                    if time!='split':
                        p=[paths[i,time,kw['mode']] for i in a.id]
                        a['entry']=[q['price'] for q in p];a['width']=[q['width'] for q in p]
                        assert a.width.between(.03,.05,inclusive='left').all()
                        a['initial_stop']=F.loc[a.id,'pivot'].values
                        a['target1']=2*a.entry-a.initial_stop
                        if kw['mode']=='trim':a['target2']=5*a.entry-4*a.initial_stop
                    fills.append(a.assign(**info))
                    mo=z.groupby(z.date.str[:7]).change.sum().rename('marked').to_frame()
                    mo['days']=a.groupby(a.buy.str[:7]).buy.nunique()
                    mo['count']=a.groupby(a.buy.str[:7]).size()
                    months.append(mo.fillna(0).reset_index().assign(**info))
                if tag=='factor' and time in ('now','late'):
                    w=sim(tag,start,'2026-12-11',time=time,**kw)[0]
                    dl=F[F.source==tag].deadline.iloc[0]
                    for end in [dl,'2026-12-11']:
                        g=w[(w.buy>END)&(w.buy<=end)]
                        tail.append(dict(**info,through=end,n=len(g),open=sum(g.why=='open'),mtm=g.net.sum()))
    for x,name in [(pd.DataFrame(out),'validation'),(pd.concat(curves),'marks'),(pd.concat(orders),'orders'),(pd.concat(fills),'fills'),
                   (pd.concat(months),'months'),(pd.DataFrame(tail),'tail')]:write(x,name)
    s=pd.DataFrame(out)
    print(s[(s.time=='now')&(s.start=='2023-01-01')]['label n days median median_n empty empty_days win streak used net avg best ex3 ex25 dd stale months_pos lo hi day_net three_net both_net both_stress peak_n peak_r'.split()].round(3).to_string())
    print(s[(s.time.isin(['now','late','slip']))&(s.tag=='factor')]['label time n net ex25 ex3 stress'.split()].round(2).to_string())
    print(pd.DataFrame(tail).query("time=='now'").round(3).to_string())
def random():
    ds=CAL['archive'];runs=[]
    for name in ['ref','steady','active','spread']:
        kw=C[name]
        for seed in range(300):
            rng=np.random.default_rng(seed)
            clocks=dict(zip(ds,np.where(rng.random(len(ds))<.5,'late','now')))
            for typ,k in [('mixed',dict(clock=clocks)),('random',dict(seed=seed))]:
                a=sim(**kw,**k)[0]
                runs.append(dict(label=name,seed=seed,test=typ,n=len(a),net=a.net.sum(),ex3=a.net.sum()-a.net.nlargest(3).sum(),stress=a.stress.sum()))
    d=pd.DataFrame(runs);write(d,'reruns')
    print(d.groupby(['label','test']).net.quantile([.05,.50,.95]).unstack().round(2))
if __name__=='__main__':
    full();random();protected()
