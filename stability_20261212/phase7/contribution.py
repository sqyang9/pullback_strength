from decision7 import *
def report():
    out=[];diag=[];cohorts=[]
    for tag in ['archive','factor']:
        e=Engine(tag,'dip')
        for start in ([START,'2024-01-01'] if tag=='archive' else ['2024-01-01']):
            basecycle=dict(final['early'],pool='base')
            for t in ['greenPM','green14']:
                ref=e.walk7(start=start,when=t,**basecycle)
                for k in ('early','delayed'):
                    v=e.walk7(start=start,when=t,**final[k])
                    a=v[0];a1=a[a.kind=='base'].set_index(['buy','sym']);ar=ref[0].set_index(['buy','sym']);common=a1.index.intersection(ar.index)
                    m=metrics(v);q=metrics(ref)
                    out.append(dict(label=k,tag=tag,start=start,clock=t,green_n=q['n'],green_net=q['net'],green_stale=q['stale'],green_dd=q['dd'],common=len(common),
                        changed=a1.loc[common].pnl.sum()-ar.loc[common].pnl.sum(),added=a1.drop(common).pnl.sum(),missed=ar.drop(common).pnl.sum(),
                        total=m['net']-q['net'],**m))
                    if tag=='archive' and start==START and k=='early' and t=='greenPM':
                        r=a.copy();r['year']=r.buy.str[:4]
                        print(r.groupby(['year','kind']).pnl.agg(['sum','size']).round(2))
                        for sym,row in r.iterrows():
                            x=e.data[row.sym][0];j=np.searchsorted(x[0],nday(row.buy))
                            _,up,strong,heat=e.state(row.sym,j)
                            cohorts.append(dict(sym=row.sym,day=row.buy,kind=row.kind,up=up,strong=strong,heat=heat,pnl=row.pnl))
                        mo=v[2].groupby(v[2].day.str[:7]).change.sum().to_numpy()
                        rng=np.random.default_rng(27)
                        ix=(rng.integers(0,43,(10000,15,1))+np.arange(3))%43
                        print('block total',np.quantile(mo[ix.reshape(10000,-1)[:,:43]].sum(axis=1),[.025,.975]))
        e.price.cache_clear();del e;gc.collect()
    write(out,'contribution');write(cohorts,'cohorts')
    print(pd.DataFrame(out)['label tag start clock green_n green_net green_stale n net total supp_net changed added missed'.split()].round(1).to_string(index=False))
    protected()
if __name__=='__main__':report()
