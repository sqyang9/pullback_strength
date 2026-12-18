from test7 import *
def study(e):
    result=[]
    a,l,z,r,b=e.walk7()
    for row in r.itertuples():
        def change(s,n):
            x,h,_,_=e.data[s];start=e.idays[row.day]
            j=np.searchsorted(x[0],e.ds[start]);end=np.searchsorted(x[0],e.ds[start+n])
            return x[4,end]/h[j,1,0]-1 if end<len(x[0]) and x[0,end]==e.ds[start+n] else np.nan
        cf=e.walk7(block={row.day})
        delta=a.pnl.sum()-cf[0].pnl.sum()
        new=a[(a.buy==row.day)&(a.sym==row.new)].iloc[0]
        old=a[(a.buy==row.original)&(a.sym==row.old)].iloc[0]
        result.append(dict(day=row.day,old=row.old,new=row.new,edge=row.gap,heat=row.heat,old5=change(row.old,5),new5=change(row.new,5),
          diff5=change(row.new,5)-change(row.old,5),diff20=change(row.new,20)-change(row.old,20),oldpnl=old.pnl,newpnl=new.pnl,delta=delta))
    v=pd.DataFrame(result);write(v,'switch_review');print(v.round(3).to_string(index=False));print(v.mean(numeric_only=True))
    t=batch(e,{f'{mode}_{k}':dict(switch=mode,hot=k) for mode in ('strict','patient') for k in (.6,.8,1.,1.2)},'heat',details=False)
    brief(t)
if __name__=='__main__':study(Engine('archive'))
