from score import *
from inputs import protected
from replay import sell
def run():
    f=pd.read_parquet(D/'archive.parquet')
    q=pd.read_parquet(D/'exit_archive.parquet')
    d=pd.concat([f[f['style'].isin(['base','combo'])],q[q['style'].isin(['G','H'])]],ignore_index=True)
    ref=pd.read_csv(ROOT/'phase2/archive_orders.csv',dtype={'sym':str})
    for rule,ex,orig in [('A','base','base'),('W','base','base5'),('W','combo','combo5')]:
        a=f[(f.rule==rule)&(f['style']==ex)]
        b=ref[(ref.fill==1)&(ref.rule==orig)&(ref.scenario=='slip')&(ref.d1>='2023')]
        z=a.merge(b,on=['sym','d0','d1','buy','sell'],suffixes=['','_prev'],validate='1:1')
        assert len(z)==len(a)==len(b) and np.allclose(z.net,z.net_prev,atol=1e-8)
        print('reproduced',rule,ex,len(z),flush=True)
    ds=[]
    for src in ['archive','factor']:
        x=pd.read_parquet(D/(src+'.parquet'))
        u=x[x.rule.isin(['A','B','W','C','D','E','F'])&(x['style']=='base')].copy()
        u['early']=(u.hold<=5)&(u.net<0)
        u['loss']=u.net<0
        u['big']=u.net>=3
        u['win']=u.net>0
        u['is25']=u.buy.str.startswith('2025')
        for rule,t in u.groupby('rule'):
            for slot,v in [('all',t),*t.groupby('t')]:
                ds.append(dict(source=src,rule=rule,slot=slot,n=len(v),break0=v.entry_break.mean(),early=v.early.mean(),win=v.win.mean(),
                               big=v.big.sum(),avg=v.net.mean(),net=v.net.sum(),ex25=v.loc[~v.is25,'net'].sum(),loss=v.loc[v.loss,'net'].mean()))
    out=pd.DataFrame(ds)
    csv(out,'slot')
    print(out[(out.source=='archive')&((out.slot=='all')|out.rule.isin(['F','B']))].round(3).to_string(index=False),flush=True)
    r=d[d.rule.isin(['A','B','W','F'])].copy()
    stats=[];detail=[]
    for (rule,style),u in r.groupby(['rule','style']):
        # Random tie orders: shuffle only names with the same buy date and same earliest slot.
        a=u[u.t.eq(u.groupby('buy').t.transform('min'))].sort_values(['buy','sym'])
        orders=[v.index.to_numpy() for _,v in a.groupby('buy')]
        rng=np.random.default_rng(20261212)
        days=a.buy.to_dict();sell=a.sell.to_dict()
        ix=np.vstack([rng.choice(ii,100,replace=True) for ii in orders]).T
        for num,ids in enumerate(ix):
            keep=[];openpos=[]
            for j in ids:
                openpos=[e for e in openpos if e>=days[j]]
                if len(openpos)<4:
                    openpos.append(sell[j]);keep.append(j)
            h=u.loc[keep];w=h[~h.buy.str.startswith('2025')]
            detail.append(dict(rule=rule,style=style,seed=num,n=len(h),win=(h.net>0).mean(),net=h.net.sum(),
                               ex25=w.net.sum(),ex25stress=w.stress.sum(),med=h.buy.groupby(h.buy.str[:7]).size().reindex(pd.period_range('2023-01','2026-07',freq='M').astype(str),fill_value=0).median()))
    a=pd.DataFrame(detail)
    csv(a,'cap_trials')
    for (rule,style),v in a.groupby(['rule','style']):
        stats.append(dict(rule=rule,style=style,n=v.n.median(),med=v.med.median(),win=v.win.median(),net=v.net.median(),ex25=v.ex25.median(),
                          pos=(v.net>0).sum(),ex25pos=(v.ex25>0).sum(),stresspos=(v.ex25stress>0).sum(),lo=v.net.quantile(.05),hi=v.net.quantile(.95)))
    csv(stats,'cap_stats')
    print(pd.DataFrame(stats).round(3).to_string(index=False))
    # Preserve actual pairing between timing variants, including no-trades.
    a=f[f['style']=='base'];pairs=[]
    for left,right in [('W','B'),('A','B'),('D','F'),('C','F')]:
        m=a[a.rule==left].merge(a[a.rule==right],on=['sym','d0'],how='outer',suffixes=['_a','_b'],indicator=True,validate='1:1')
        for group,g in m.groupby('_merge',observed=True):
            pairs.append(dict(a=left,b=right,group=group,n=len(g),na=g.net_a.sum(),nb=g.net_b.sum(),delta=g.net_b.sum()-g.net_a.sum(),
                        nwin_a=(g.net_a>0).sum(),nwin_b=(g.net_b>0).sum(),break_a=g.entry_break_a.sum(),break_b=g.entry_break_b.sum()))
    csv(pairs,'paired')
    print(pd.DataFrame(pairs).round(3).to_string(index=False))
    assert not f.duplicated(['rule','style','buy','sym']).any()
    for _,v in f.groupby(['rule','style']):
        assert not (v.sort_values(['sym','buy']).groupby('sym').sell.shift()>=v.sort_values(['sym','buy']).buy).any()
    for g in [f,q]:
        assert np.allclose(g.net,(g.proceeds-1.002*g.price)/(g.price-g['pivot']))
    for file in ['summary','exit_summary']:
        z=pd.read_csv(D/(file+'.csv'))
        s=z[(z.start==2023)&~z.cap]
        print(file,len(s),'positive ex25',sum(s.ex25>0),'lo>0',sum(s.lower>0))
    protected()
if __name__=='__main__':run()
