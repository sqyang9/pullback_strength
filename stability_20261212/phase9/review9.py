from engine9 import *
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

B=('first','noon','repeat')
variants={
'original':dict(riskmode='guard'),
'fixed':dict(riskmode='equal'),
'market':dict(riskmode='market'),
'early':dict(riskmode='early'),
'late':dict(riskmode='late'),
'earlyPull':dict(riskmode='validated'),
'protected':dict(riskmode='filtered'),
'hold':dict(riskmode='guard',trailmode='hold'),
'earlyHold':dict(riskmode='early',trailmode='hold'),
'contract':dict(riskmode='guard',policy='contract'),
'shrink':dict(riskmode='guard',policy='shrink'),
'touch':dict(riskmode='guard',policy='touch'),
'together':dict(riskmode='guard',policy='together'),
'rank':dict(riskmode='guard',rank='confirm'),
'also':dict(riskmode='guard',groups=B,policy='also'),
'again':dict(riskmode='guard',groups=B,policy='again'),
'watch':dict(riskmode='guard',groups=B,policy='watch'),
'rewash':dict(riskmode='guard',groups=B,policy='rewash'),
'joint':dict(riskmode='validated',groups=B,policy='watch',trailmode='hold')}
def run():
    rows=[];frames=[[] for _ in range(5)];pair=[];lev=[];ann=[]
    ref=pd.read_csv(D.parent/'phase8/review.csv')
    for tag in ['archive','factor']:
        e=Engine(tag)
        for start in ([START,'2024-01-01'] if tag=='archive' else ['2024-01-01']):
            for label,kw in variants.items():
                for end in (END,e.cal[-1]):
                    for when in (['normal','late','cost'] if end==END else ['normal']):
                        meta=dict(label=label,tag=tag,start=start,end=end,clock=when)
                        out=e.walk(start=start,end=end,when=when,clock='mixed',env='dryRed',**kw)
                        a,l,z,r,b=out
                        s=metrics(out)
                        if label=='original':
                            check=ref[(ref['mode']=='guard')&(ref.tag==tag)&(ref.label=='reserve')&(ref.start==start)&(ref.end==end)&(ref.clock==when)].iloc[0]
                            assert s['n']==check.n and abs(s['net']-check.net)<.01,(meta,s['net'],check.net)
                        new=a[a.family!='first']
                        rows.append(dict(**meta,**s,risk=a.initial_risk.sum(),early_n=sum(a.stage=='early'),early_net=a[a.stage=='early'].pnl.sum(),reduced=sum(a.boost),supp=len(new),added=new.pnl.sum(),missing=a.missing.sum()))
                        if when!='normal':continue
                        audit(out)
                        if end!=END:continue
                        for f,v in zip(frames,[a,l,z,b,e.log]):f.append(v.assign(**meta))
                        if label=='original':original=a.set_index(['sym','buy'])
                        cur=a.set_index(['sym','buy'])
                        common=cur.index.intersection(original.index)
                        pair.append(dict(**meta,shared=len(common),shared_net=cur.loc[common].pnl.sum()-original.loc[common].pnl.sum(),lost=len(original)-len(common),lost_net=original.drop(common).pnl.sum(),new=len(cur)-len(common),new_net=cur.drop(common).pnl.sum(),delta=cur.pnl.sum()-original.pnl.sum()))
                        for year,g in z.groupby(z.day.str[:4]):
                            ann.append(dict(**meta,year=year,net=g.change.sum(),n=sum(a.buy.str[:4]==year)))
                        if label=='fixed':
                            for mode in ('early','late','validated','filtered','market'):
                                weight=np.where(a.pull==1,1.,.5)
                                focus=(a.stage==('late' if mode=='late' else 'early'))
                                if mode in ('validated','filtered'):focus=focus&(a.pull==1)
                                weight[focus]=1.5
                                if mode=='filtered':weight[(~a.bull)|(a.distance>.08)]=.5
                                if mode=='market':weight=np.where(a.bull,1.5,.5)
                                weight/=weight.mean()
                                delta=(weight-1)*a.R
                                months=pd.period_range(start,END,freq='M').astype(str)
                                vals=delta.groupby(a.buy.str[:7]).sum().reindex(months,fill_value=0).values
                                n=len(vals);idx=(np.random.default_rng(9).integers(0,n,(5000,(n+2)//3,1))+np.arange(3))%n
                                lo,hi=np.quantile(vals[idx.reshape(5000,-1)[:,:n]].sum(axis=1),[.025,.975])
                                lev.append(dict(tag=tag,start=start,mode=mode,n=len(a),base=a.R.sum(),delta=delta.sum(),low=lo,high=hi,ex3=delta.drop(a.R.nlargest(3).index).sum()))
                write(rows,'review')
            print('done',tag,start,flush=True)
        del e;gc.collect()
    for f,name in zip(frames,['trades','sales','nav','lines','choices']):write(pd.concat(f),name)
    write(ann,'annual');write(pair,'attribution');write(lev,'normalized')
    table=pd.DataFrame(rows)
    print(table[(table.start==START)&(table.end==END)&(table.clock=='normal')]['label n early_n reduced supp added closed_win months net ex3 ex25 dd stale'.split()].round(2).to_string(index=False))
    print(pd.DataFrame(lev).round(2).to_string(index=False))
    protected()
if __name__=='__main__':run()
