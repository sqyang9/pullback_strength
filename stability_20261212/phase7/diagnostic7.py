from export7 import read
from engine7 import fee,write,pd,np
def diagnose():
    a=read('locked_trades');l=read('locked_sales');b=read('locked_lines')
    t=a[a.label=='frozen'];l=l[l.label=='frozen'];b=b[b.label=='frozen']
    results=[]
    for v in t[t.stub!=''].itertuples():
        sales=l[(l.sym==v.sym)&(l.buy==v.buy)]
        at=sales[sales.left==100].iloc[0]
        proceeds=at.price*(at.qty+100)
        diff=v.pnl+v.debit-(sales[sales.day<at.day].credit.sum()+proceeds-fee(proceeds))
        before=b[(b.buy==v.buy)&(b.sym==v.sym)&(b.day<at.day)]
        results.append(dict(sym=v.sym,buy=v.buy,stub=v.stub,sold=v.sold,reason=at.reason,
                  gain=diff,kind=v.kind,strong=before.strong.iloc[-1] if len(before) else None))
    u=pd.DataFrame(results)
    write(u,'tail_effect')
    print(u.groupby(['kind','reason']).gain.agg(['size','sum','median','max']))
    print('tail',u.gain.sum(),(u.gain>0).sum(),u.nlargest(3,'gain').gain.sum(),u.gain.median())
    print(u.groupby('strong',dropna=False).gain.agg(['size','sum','median','max']))
    print('short',(t[t.second!=''].gap.astype(float)<=2).sum())
    g=t[t.kind=='base'].set_index(['buy','sym']);r=a[a.label=='core'].set_index(['buy','sym'])
    common=g.index.intersection(r.index)
    print('common and change',len(common),g.loc[common].pnl.sum()-r.loc[common].pnl.sum(),'missed',len(r.drop(common)),r.drop(common).pnl.sum(),'added',len(g.drop(common)),g.drop(common).pnl.sum())
    print('missing',t.missing.sum())
    print('main annual',t.groupby([t.buy.str[:4],t.kind]).pnl.agg(['size','sum']))
    m=read('extend_months');p=read('extend_trades');z=read('extend_nav')
    for label in ['archive','factor']:
        d=m[m.label==label].iloc[:-1];print(label,'complete',len(d),d.buys.median(),(d.buys>=8).sum(),(d.pnl>0).sum())
        v=p[(p.label==label)&(p.buy>'2026-01-30')]
        h=z[(z.label==label)&(z.day>'2026-01-30')]
        print('stale',len(h),h.bull.sum(),h.change.sum(),v.groupby('kind').pnl.agg(['size','sum']))
if __name__=='__main__':diagnose()
