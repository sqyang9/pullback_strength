from portfolio import *
def diag(label,pool,alloc,mode):
    a,b,_=sim(allocation=alloc,pool=pool,mode=mode)
    s,d=curve(a,'archive','2023-01-01',END,mode,'now')
    stagnant=a[(a.buy>s['peak'])&(a.buy<s['recovery'])]
    late=sim(allocation=alloc,pool=pool,mode=mode,time='late')[0]
    common=a[a.id.isin(late.id)]
    missed=a[~a.id.isin(late.id)]
    new=late[~late.id.isin(a.id)]
    on_order=[paths[r.id,'late',mode] for r in a.itertuples()]
    no_fill=a[[not t for t in on_order]]
    repriced=sum(t['net']*r.weight-r.net for t,r in zip(on_order,a.itertuples()) if t)
    gained=sum(paths[r.id,'late',mode]['net']*r.weight for r in b[~b.fill].itertuples() if paths[r.id,'late',mode])
    delta=late.net.sum()-a.net.sum()
    ans=dict(label=label,peak=s['peak'],recovery=s['recovery'],n=len(stagnant),days=stagnant.buy.nunique(),net=stagnant.net.sum(),
        common=len(common),missed=len(missed),lost=missed.net.sum(),new=len(new),added=new.net.sum(),no_fill=len(no_fill),no_R=no_fill.net.sum(),repriced=repriced,
        gained=gained,realloc=delta+no_fill.net.sum()-repriced-gained,delta=delta)
    if label=='reference':
        print(a.nlargest(6,'net')[['sym','buy','sell','net']])
        print(no_fill.nlargest(5,'net')[['sym','buy','net']])
        print(s)
        print(d[d.date.isin(['2023-05-04','2023-05-05','2023-05-08','2023-05-09'])])
        print(stagnant.groupby(stagnant.buy.str[:4]).net.agg(['size','sum']))
    return ans
if __name__=='__main__':
    f=pd.DataFrame([diag(*d) for d in DESIGNS])
    write(f,'diagnosis')
    print(f.iloc[[1,2,4,5,9]].round(2).to_string())
    a=F[(F.source=='archive')&(F.buy<=END)&F['first']&(F.t==0)].copy()
    a['n']=a.groupby('buy').id.transform('size') if 'id' in a else a.groupby('buy').sym.transform('size')
    a['delay']=a.b-a.i
    a['gap']=a.ceiling/a['pivot']-1
    for time in ['now','late']:
        a[time]=[t['net'] if (t:=paths[idx,time,'H']) else 0 for idx in a.index]
        a[time+'cap']=a[time].clip(upper=3.)
    a['up']=a.morning>.5
    a['dense']=a.n>1
    a['year']=a.buy.str[:4]
    for field in ['year',['dense','up'],'delay','morning','rs60','hour_ret','gap','plan_width']:
        by=pd.qcut(a[field],4,duplicates='drop') if field not in ['year',['dense','up']] else field
        print(a.groupby(by,observed=True)[['now','late','nowcap','latecap']].mean().round(3))
