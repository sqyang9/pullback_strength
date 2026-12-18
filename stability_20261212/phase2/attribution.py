"""Decompose fixed equal risk weights. Draws do not alter candidate lists or positions."""
from stats import read
from replay import HERE, np, pd

def run():
    rng=np.random.default_rng(20261212)
    n=20000
    raw,_=read('archive')
    d=raw[(raw.scenario=='slip')&(raw.d1>='2017')&(raw.rule=='base5')].sort_values(['buy','sym'])
    grouped=[]
    draws=np.zeros(n)
    big=np.zeros(n)
    theory=0
    for date,g in d.groupby('buy'):
        v=g.net.to_numpy()
        assert (g.planned==len(v)).all()
        chosen=v[rng.integers(0,len(v),size=n)]
        draws+=chosen
        big+=(chosen>=3)
        theory+=v.var()
        grouped.append(dict(buy=date,group=min(len(v),3),n=len(v),fills=g['fill'].sum(),net=v.sum(),
                            capped=v.mean(),winner=(v>=3).sum(),top=v.max(),bottom=v.min()))
    days=pd.DataFrame(grouped)
    assert np.isclose(days.capped.sum(),d.capped.sum())
    assert abs(draws.mean()-d.capped.sum())<5*np.sqrt(theory/n)
    rows=[]
    for group,g in days.groupby('group'):
        rows.append(dict(group=group,days=len(g),fills=g.fills.sum(),total=g.net.sum(),capped=g.capped.sum(),
                    worst=g.net.min(),best=g.net.max(),pos=(g.net>0).sum(),neg=(g.net<0).sum(),
                    without_2025=g.loc[~g.buy.str.startswith('2025'),'net'].sum(),
                    without_best=g.net.sum()-g.net.max(),winners=g.winner.sum()))
    print(pd.DataFrame(rows).round(3).to_string(index=False))
    pd.DataFrame(rows).to_csv(HERE/'attribution.csv',index=False)
    daily=dict(days=len(days),multi=(days.n>1).sum(),days2025=days.loc[days.buy.str.startswith('2025'),'net'].sum(),
        same_budget_net=days.capped.sum(),mean=draws.mean(),sd=np.sqrt(theory),p05=np.quantile(draws,.05),
        median=np.median(draws),p95=np.quantile(draws,.95),negative=(draws<0).mean(),big_expected=big.mean())
    print(daily)
    pd.DataFrame([daily]).to_csv(HERE/'selection_reference.csv',index=False)

if __name__=='__main__':run()
