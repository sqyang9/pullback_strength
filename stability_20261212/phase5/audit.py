from check import *
import hashlib
def attribution():
    result=[];costs=[];year=[];switch=[]
    for name in ['ref','steady','active','spread']:
        kw=C[name]
        a,b,c=sim(**kw)
        for y,g in a.groupby(a.buy.str[:4]):
            year.append(dict(label=name,year=y,n=len(g),days=g.buy.nunique(),win=(g.net>0).mean(),net=g.net.sum(),ex1=g.net.sum()-g.net.max()))
        x,y=[sim(t,'2024-01-01',**kw)[0].set_index(['sym','buy']) for t in ['archive','factor']]
        m=x.index.intersection(y.index)
        delta=y.loc[m].net.sum()-x.loc[m].net.sum()
        result.append(dict(label=name,common=len(m),change=delta,archive_only=len(x)-len(m),archive=x.drop(m).net.sum(),factor_only=len(y)-len(m),factor=y.drop(m).net.sum(),total=y.net.sum()-x.net.sum()))
        assert np.isclose(delta+y.drop(m).net.sum()-x.drop(m).net.sum(),y.net.sum()-x.net.sum())
        late=sim(time='late',**kw)[0]
        no=0;lost=0;repriced=0;new=0;skip=Counter()
        for r in b.itertuples():
            p=paths[r.id,'now',kw['mode']];q=paths[r.id,'late',kw['mode']]
            if p and q:repriced+=r.weight*(q['net']-p['net'])
            if not p and q:new+=r.weight*q['net']
            if p and not q:
                no+=1;lost+=r.weight*p['net']
                row=F.loc[r.id];j=int(row.b)*4
                x,h,ok,match=load5('archive',r.sym)
                op=h[j+2,0];P=row['pivot']
                if not np.isfinite(op+h[j+1,2]):cause='missing'
                elif h[j+1,2]<P:cause='break'
                elif 1-P/op<.03:cause='below'
                else:cause='above'
                skip[cause]+=1
        total=late.net.sum()-a.net.sum()
        costs.append(dict(label=name,miss=no,lost=lost,repriced=repriced,new=new,residual=total+lost-repriced-new,total=total,**skip))
        if name=='ref':continue
        for tag,params in [('old_exit',dict(kw,mode='H')),('old_rank',dict(kw,orderer=None)),('no_breadth',dict(kw,screen=None)),('candidate',kw)]:
            for time in ['now','late']:
                st,*_=measured(params,time)
                switch.append(dict(label=name,test=tag,time=time,**st))
    for d,fn in [(year,'years'),(result,'sources'),(costs,'delay'),(switch,'controls')]:
        write(d,fn)
        f=pd.DataFrame(d)
        if fn=='controls':print(f[f.label=='active']['test time n net best ex3 stale dd months_pos'.split()].round(3))
        else:print(f.round(3).to_string())
def audit():
    rows=[];checks=0
    for variant,room,cut in [('steady',2,2),('active',2,4),('spread',6,3)]:
        for time in ['now','late']:
            a,orders,_=sim(**C[variant],time=time)
            f=F[(F.source=='archive')&(F.t==0)&F['first']&(F.buy<=END)&(F.morning>=.40)].drop_duplicates(['buy','sym'])
            for dt,batch in f.groupby('buy'):
                held=a[(a.buy<dt)&(a.sell>=dt)]
                tickers=[r for r in batch.itertuples() if r.sym not in set(held.sym)]
                k=len(held);n=len(tickers);strong=n>=2 and batch.morning.iloc[0]>.5
                slots=2 if strong and k<=6-room else 1
                if not strong and held.weight.sum()>=cut:slots=0
                slots=min(8-k,slots)
                tickers.sort(key=lambda r:(abs(r.hour_ret-.0125),hashlib.sha256(('phase4/'+r.sym).encode()).hexdigest()))
                o=orders[orders.buy==dt]
                assert list(o.id)==[r.Index for r in tickers[:slots]]
                assert (o.weight==(.5 if strong else .25)).all()
                checks+=1
            if time=='late':continue
            for r in a.itertuples():
                old=paths[r.id,time,'H'];tr=paths[r.id,time,'trim']
                assert old['sell']==r.sell and old['part']==r.partial
                diff=tr['series']-old['series']
                if not np.any(abs(diff)>1e-9):continue
                q=F.loc[r.id];x,h,ok,match=load5('archive',r.sym)
                e=tr['price'];risk=e-q['pivot'];target=e+4*risk
                j=int(q.b)
                first=None
                for i in range(j+1,j+len(diff)):
                    if np.nanmax(h[i*4:i*4+4,1])>=target:
                        first=i-j;break
                assert first is not None
                assert np.allclose(diff[:first],0)
                paid=(old['series'][first:]*risk+1.002*e)/.999
                residual=3*paid-2*(e+risk)
                assert np.allclose(diff[first:],.999*.25*(target-residual)/risk)
                rows.append(dict(label=variant,sym=r.sym,buy=r.buy,sell=r.sell,part=r.partial,trim=dates[r.id][first],target=target,prior=old['net']*r.weight,after=r.net,impact=diff[-1]*r.weight))
    write(rows,'realizations')
    print('verified batches',checks)
    x=pd.DataFrame(rows);print(x.groupby('label').impact.agg(['size','sum','median']))
    print(x[x.label=='active'].sort_values('impact').iloc[[0,-1]].to_string())
if __name__=='__main__':attribution();audit()
