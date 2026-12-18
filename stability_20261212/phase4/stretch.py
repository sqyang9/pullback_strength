"""Post-selection diagnostics. Fixed parameters, no re-selection."""
from book import *
from build4 import aligned,readhour,load,nday,calc,inside,date,Counter
def latest(f):
    # Even the last 60 days are included, independent of observed outcome. Any unsold remainder is marked separately.
    w=pd.read_csv(D/'watch.csv',dtype={'sym':str})
    for tag,cut in [('factor','2026-12-11'),('archive','2026-11-06')]:
        core=f[f.source==tag].copy()
        end=core.deadline.max()
        recent=w[(w.source==tag)&(w.buy>end)].copy()
        tail=[]
        for z in recent.itertuples(index=False):
            x=load(tag,z.sym)
            day=x[0];b=np.searchsorted(day,nday(z.buy));i=np.searchsorted(day,nday(z.d0))
            bars,good,dry,matched=aligned(x,readhour(z.sym,nday(cut)),Counter())
            p=x[2,i-60:i].max();c0=x[4,i];op=bars[4*b+1,0]
            status='missing' if not np.isfinite(op) else 'outside' if not inside(op,p,c0) else 'slippage' if not inside(op*1.001,p,c0) else 'fill'
            e=op*1.001
            until='';why='';net=0.
            if status=='fill':
                try:
                    k,amount,why,miss,left=calc(x,b,b+60,1,p,e,bars,'H')
                    until=date(day[k])
                except ValueError:
                    # No final sale. In this case a partial target can have occurred, but not a filled full exit.
                    marked_price=x[4,-1];target=2*e-p
                    partial=any((bars[4*k:4*k+4,1]>=target).any() if good[4*k:4*k+4].all()
                                else x[2,k]>=target for k in range(b+1,len(day)))
                    amount=target*2/3+marked_price/3 if partial else marked_price
                    until='9999-12-31';why='open'
                net=(amount*.999-e*1.002)/(e-p)
            tail.append(dict(z._asdict(),price=e,fill=int(status=='fill'),status=status,sell_H=until,net_H=net,why_H=why,quote_width=1-p/e))
        extra=pd.DataFrame(tail)
        merged=pd.concat([core,extra],ignore_index=True)
        bk=Book(merged)
        for env in ('joint','reserve'):
            r,l=bk.walk(env,'mix','H',1,log=True)
            v=records(r)
            q=trace(l)
            ix=v[v.buy>STUDY_END].join(merged[['why_H','d0','plan_width']],on='id')
            active=ix[ix['fill']==1]
            closed=active[active.sell<=cut]
            partial=active[active.sell>cut]
            print(tag,env,len(recent),'new orders',len(ix),'closed',len(closed),round(closed.net.sum(),3),
                  'open',len(partial),round(partial.net.sum(),3),'full marked',round(active.net.sum(),3))
            yield ix.assign(source=tag,env=env,cut=cut,complete=ix.buy<=end)
def robust(p):
    rows=[]
    for env in ['joint','reserve']:
        s=p[(p.env==env)&(p.k==1)&(p['style']=='H')]
        filled=s[s['fill']==1].copy()
        for name,u in [('normal',filled),('exclude_top',filled[filled.net!=filled.net.max()]),('cost40',filled.assign(net=filled.stress))]:
            g=u.groupby(u.buy.str[:7])[['net','weight']].sum().reindex(pd.period_range('2023-01','2026-07',freq='M').astype(str),fill_value=0)
            rng=np.random.default_rng(20261213)
            for block in [1,3,6]:
                samples=[]
                for _ in range(10):
                    idx=((rng.integers(0,43,(5000,-(-43//block)))[:,:,None]+np.arange(block))%43).reshape(5000,-1)[:,:43]
                    v=g.to_numpy()[idx].sum(axis=1)
                    samples.extend(v[:,0]/v[:,1])
                lo,hi=np.quantile(samples,[.025,.975])
                rows.append(dict(env=env,name=name,months=block,lo=lo,hi=hi))
        print(env,'by risk',filled.groupby('weight').net.agg(['size','sum']).round(3))
        print(env,'exit year',filled.groupby(filled.sell.str[:4]).net.sum().round(3).to_dict())
        print('two best removed',filled.net.sort_values().iloc[:-2].sum(), 'top stocks',filled.groupby('sym').net.sum().nlargest(3).to_dict())
    print(pd.DataFrame(rows).round(4).to_string(index=False))
    csv(rows,'alternate_ci')
def compare(d):
    book=Book(d)
    ledger=[]
    for env in ['reserve','either','joint']:
        for seed in range(200):
            v,_=book.walk(env,'random','H',1,seed=seed)
            ledger.append(dict(env=env,seed=seed,**summary_quick(v)))
    z=pd.DataFrame(ledger)
    print(z.groupby('env')[['n','net','ex25']].median())
    csv(ledger,'random_extra')
    # Isolate two mechanisms using the already fixed reserve portfolio.
    from evaluate import attribution
    a=attribution(d,'reserve')
    csv(a,'reserve_matched')
    for label,g in a.groupby('weight'):
        print('matched group',label,'n',len(g),'lift vs all',g.lift.sum(),'ex best lift',g.lift.sum()-g.lift.max())
    # Leave one buy date out and resimulate later capital constraints.
    rows=[]
    for e in ('reserve','joint'):
        base,_=book.walk(e,'mix','H',1)
        for omit in [max(base,key=lambda r:r[6])[1],'2024-10-14','2024-10-17']:
            p=Book(d[d.buy!=omit])
            r,_=p.walk(e,'mix','H',1)
            rows.append(dict(env=e,omit=omit,**summary_quick(r)))
    print(pd.DataFrame(rows).round(3).to_string(index=False));csv(rows,'remove_day')
def main():
    f=read_plans()
    csv(pd.concat(latest(f),ignore_index=True),'tail_marked')
    p=pd.read_csv(D/'selected.csv',dtype={'sym':str})
    robust(p)
    compare(f[(f.source=='archive')&(f.buy<=STUDY_END)])
if __name__=='__main__':main()
