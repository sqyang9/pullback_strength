from hybrid import *
from market6 import protected
focus=variants()['slow_vacant_3_0.75']
cases={'slow':focus,'replace':dict(focus,switch='strict'),'switch':test['switch'],'classic':test['classic'],'active':test['active'],'two':test['two'],'runner':test['runner'],'green':configs['green']}
def audit(out,key1):
    a,l,z,r,b=out
    flow=z.day.map(l.groupby('day').credit.sum()).fillna(0)-z.day.map(a.groupby('buy').debit.sum()).fillna(0)
    assert np.allclose(z.cash,CASH+flow.cumsum(),rtol=0,atol=.00001)
    assert (a.qty%100==0).all() and ((a.entry-a.stop)/a.entry).between(.03,.05,inclusive='left').all()
    assert (l.day>l.buy).all() and (l.qty%100==0).all() and (l.left>=0).all()
    assert (a.debit<=75000).all() and z.cash.min()>0 and z.held.max()<=4
    assert (l[l.reason=='trail2'].left==100).all()
    assert not ((l.left>0)&(l.qty<200)&l.sym.str.startswith('688')).any()
    for v in a.itertuples():
        legs=l[(l.sym==v.sym)&(l.buy==v.buy)]
        if v.sold:
            assert abs(legs.credit.sum()-v.debit-v.pnl)<.00001 and legs.qty.sum()==v.qty
        if v.second:
            d=b[(b.sym==v.sym)&(b.buy==v.buy)&(b.day<v.second)]
            assert len(d) and d.trail.is_monotonic_increasing and v.first<v.second
            assert abs(legs[legs.reason=='trail2'].line.iloc[0]-d.trail.iloc[-1])<.000001
    for s in r.itertuples():
        old=a[(a.buy==s.original)&(a.sym==s.old)].iloc[0]
        assert s.gap>=.08 and s.heat<1 and old['first']=='' and old.sold==s.day and old.qty>100
    m=z.groupby(z.day.str[:7]).change.sum().rename('pnl').to_frame()
    m['buys']=a.groupby(a.buy.str[:7]).size();m['days']=a.groupby(a.buy.str[:7]).buy.nunique()
    return m.fillna(0).reset_index().assign(label=key1)
if __name__=='__main__':
    details=[];timeline=[];months=[];risks=[]
    for tag in ['archive','factor']:
        e=Engine(tag,'dip')
        if tag=='archive':
            t=batch(e,cases,'study');brief(t);details.append(t.assign(period='full'))
            for key1,cfg in cases.items():
                u=e.walk7(**cfg);months.append(audit(u,key1))
                for kind,drop in [('3days',set(u[0].nlargest(3,'pnl').buy)),('year',set(d for d in e.cal if d.startswith('2025')))]:
                    risks.append(dict(label=key1,test=kind,**metrics(e.walk7(**cfg,skip=drop))))
        for key1,cfg in cases.items():
            begin=START if tag=='archive' else '2024-01-01'
            end=e.cal[-1]
            a,l,z,r,b=e.walk7(start=begin,end=end,**cfg)
            st=metrics((a,l,z,r,b))
            g=a[a.buy>END]
            timeline.append(dict(tag=tag,label=key1,end=end,count=len(g),result=g.pnl.sum(),postgap=z[z.day>END].change.sum(),ongoing=sum(g.reason=='open'),**st))
        for agree in (False,True):
            c=batch(e,cases,tag+'_verify'+str(agree),start='2024-01-01',agree=agree,details=False)
            details.append(c.assign(period='agree' if agree else 'matched'))
        e.price.cache_clear();del e;gc.collect()
    v=pd.concat(details);write(v,'evidence');write(timeline,'extension');write(pd.concat(months),'months');write(risks,'omissions')
    print(v.query("label=='slow'")['period tag when n closed_win months net ex25 ex3 dd stale 2026'.split()].round(2).to_string())
    print(pd.DataFrame(timeline).query("tag=='archive'")['label count result postgap ongoing stale peak recover'.split()].round().to_string())
    protected()
