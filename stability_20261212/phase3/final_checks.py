from score import *
from inputs import protected
z=pd.read_csv(D/'density_signals.csv',dtype={'sym':str})
rows=[]
for source,start in [('archive',2023),('archive',2024),('factor',2024)]:
    f=z[(z.source==source)&(z.buy>=str(start))].copy()
    for group,d in [('all',f),('3plus',f[f.planned>=3])]:
        assert d.groupby('buy').risk.sum().max()<=1.000001
        for period,g in [('full',d),*d.groupby(d.buy.str[:4])]:
            v=g[g['fill']>0];e=g[~g.buy.str.startswith('2025')]
            agg=g.groupby('buy').weighted.sum()
            rows.append(dict(source=source,start=start,group=group,period=period,plans=len(g),n=len(v),days=v.buy.nunique(),win=(v.net>0).mean(),
                            total=v.net.sum(),weighted=g.weighted.sum(),avg=g.weighted.sum()/g.risk.sum(),stress=(g.stress/g.planned).sum(),
                            ex25=e.weighted.sum(),ex25_stress=(e.stress/e.planned).sum(),exday=agg.sum()-agg.max(),top=agg.idxmax(),best=agg.max(),
                            ex25_top=e.weighted.sum()-e.groupby('buy').weighted.sum().max(),positive_days=(agg>0).sum()))
csv(rows,'density_annual')
print(pd.DataFrame(rows).query("start==2023 and group=='3plus'").round(3).to_string(index=False))
d=z[(z.source=='archive')&(z.planned>=3)]
months=pd.period_range('2023-01','2026-07',freq='M').astype(str)
g=d.groupby(d.buy.str[:7])[['weighted','risk']].sum().reindex(months,fill_value=0)
rng=np.random.default_rng(20261212)
idx=((rng.integers(0,len(g),(5000,15))[:,:,None]+np.arange(3))%len(g)).reshape(5000,-1)[:,:len(g)]
v=g.to_numpy()[idx].sum(axis=1)
print('95% density',np.quantile(v[:,0]/v[:,1],[.025,.975]))
print('profit months',sum(g.weighted>0),'no entry months',sum(g.risk==0))
print('net after 25 and largest name',d[~d.buy.str.startswith('2025')].weighted.sum()-d[~d.buy.str.startswith('2025')].weighted.max())
assert len(z[(z.source=='archive')&(z['fill']==1)])==855
for name in ['archive','factor']:
    v=pd.read_parquet(D/(name+'.parquet'))
    q=pd.read_parquet(D/('exit_'+name+'.parquet'))
    for f in [v,q]:
        assert (f.sell>f.buy).all()
        assert f.width.round(12).between(.03,.05,inclusive='left').all()
        assert (f.price<f.ceiling).all()
        assert np.allclose(f.net,(f.proceeds-1.002*f.price)/(f.price-f['pivot']))
        assert ((f.decision<f.buy)|((f.decision==f.buy)&(f.slot<f.t))).all()
protected()
