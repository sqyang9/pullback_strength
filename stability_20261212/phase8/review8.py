from next8 import *
def audit(out):
    a,l,z,r,b=out
    flow=z.day.map(l.groupby('day').credit.sum()).fillna(0)-z.day.map(a.groupby('buy').debit.sum()).fillna(0)
    assert np.allclose(z.cash,CASH+flow.cumsum(),rtol=0,atol=.00001)
    assert (a.qty%100==0).all() and ((a.entry-a.stop)/a.entry).between(.03,.05,inclusive='left').all()
    assert (l.day>l.buy).all() and (l.qty%100==0).all() and (l.left>=0).all()
    assert (a.debit<=75000).all() and z.cash.min()>0 and z.held.max()<=4
    assert (l[l.reason=='trail2'].left==100).all()
    assert (a.initial_risk<=a.budget+.00001).all() and (a.kind=='base').all()
    assert not ((l.left>0)&(l.qty<200)&l.sym.str.startswith(('688','689'))).any()
    assert not a.duplicated(['sym','d0']).any()
    closed=a[a.sold!=''].set_index(['sym','buy'])
    assert (closed.qty==l.groupby(['sym','buy']).qty.sum().reindex(closed.index)).all()
    assert not (b.groupby(['sym','buy']).stop.diff()<-.00001).any()
    assert (a.loc[a.second!='','gap']>0).all()
def book():
    return {'core':{},'firstAll':dict(env='all',clock='mixed'),
           'reserve':dict(env='dryRed',clock='mixed'),
           'plusNoon':dict(env='all',clock='mixed',groups=A,rank='core'),
           'shrink':dict(env='dryRed',clock='mixed',groups=B,rank='core',rule='quality'),
           'weakExit':dict(env='all',clock='mixed',trailmode='weak')}
def review():
    rows=[];trades=[];nav=[];sales=[];caps=[]
    for tag in ['archive','factor']:
        e=Engine(tag)
        for start in ([START,'2024-01-01'] if tag=='archive' else ['2024-01-01']):
            for label,cfg in book().items():
                for rm in ['equal','tier','legacy','tilt','guard']:
                    for end in [END,e.cal[-1]]:
                        for when in (['normal','late','cost'] if end==END and label in ('core','firstAll','reserve') else ['normal']):
                            out=e.walk(start=start,end=end,when=when,riskmode=rm,**cfg)
                            a,l,z,r,b=out
                            meta=dict(tag=tag,label=label,mode=rm,start=start,end=end,clock=when)
                            rows.append(dict(**meta,risk=a.initial_risk.sum(),green=a[a.bull].pnl.sum(),red=a[~a.bull].pnl.sum(),**metrics(out)))
                            if when=='normal':
                                audit(out)
                                trades.append(a.assign(**meta));nav.append(z.assign(**meta));sales.append(l.assign(**meta))
                write(rows,'review')
            if tag=='archive' and start==START:
                for name,allow in [('core',['first']),('60',list(B)),('all',list(C))]:
                    capacity={}
                    for dt,items in e.all_days.items():
                        if dt>END or dt<start or (name=='core' and not e.green[e.idays[dt]]):continue
                        codes=set()
                        for q,f,st in items:
                            if f not in allow:continue
                            x,h,ma,_=e.data[q.sym];j=e.market[q.Index][0]
                            op=h[j,2,0]
                            if ac.inside(op,q.pivot,q.ceiling) and ac.inside(op*1.001,q.pivot,q.ceiling) and np.isfinite(h[j,:2,2]).all() and min(h[j,:2,2])>=q.pivot:codes.add(q.sym)
                        capacity[dt]=min(2 if items[0][0].morning>.50 else 1,len(codes))
                    cap=pd.Series(capacity).groupby(lambda d:d[:7]).sum().reindex(sorted(set(d[:7] for d in e.cal if START<=d<=END)),fill_value=0)
                    caps.append(pd.DataFrame(dict(month=cap.index,scenario=name,ceiling=cap.values)))
                    print('cap',name,cap.sum(),cap.median(),(cap>=8).sum(),flush=True)
        del e;gc.collect()
    write(pd.concat(caps),'ceiling')
    for f,arr in [('trades',trades),('sales',sales),('nav',nav)]:write(pd.concat(arr),f)
    protected()
if __name__=='__main__':review()
