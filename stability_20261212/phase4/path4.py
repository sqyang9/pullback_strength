"""End-of-day marked R, including fractional sales, no position updates from future bars."""
from book import *
from build4 import aligned,readhour,load,nday,date,Counter
def position(q):
    x=load('archive',q.sym)
    d,o,h,l,c,v,rc=x
    b=np.searchsorted(d,nday(q.buy));u=np.searchsorted(d,nday(q.sell))
    bars,_,_,_=aligned(x,readhour(q.sym),Counter())
    pivot=h[np.searchsorted(d,nday(q.d0))-60:np.searchsorted(d,nday(q.d0))].max()
    e=bars[4*b+1,0]*1.001;r=e-pivot
    assert np.isclose(e,q.price)
    values={};target=e+r;partial=''
    for i in range(b,u):
        if i>b and not partial:
            for m in range(4):
                bar=bars[4*i+m,:4]
                if not np.isfinite(bar).all():
                    if m==0 and h[i]>=target:partial=date(d[i])
                    break
                if bar[1]>=target:partial=date(d[i]);break
        proceeds=(target*2+c[i])/3 if partial else c[i]
        values[date(d[i])]=(proceeds*.999-e*1.002)/r*q.weight
    if partial:assert q.partial_H
    values[q.sell]=q.net
    return pd.Series(values),partial
def run():
    f=read_plans()
    a=pd.read_csv(D/'selected.csv',dtype={'sym':str})
    v=a[(a['style']=='H')&(a.k==1)&a.env.isin(['joint','reserve'])&(a['fill']==1)].join(f[['d0','price','partial_H','fallback']],on='id')
    days=pd.read_csv(ROOT4/'archive_market.csv').date
    days=days[days.between('2023-01-01','2026-07-31')]
    paths=[];month=[];detail=[]
    for env,g in v.groupby('env'):
        series=pd.DataFrame(index=days)
        series['daily']=0.;series['realized']=0.;series['occupied']=0
        for q in g.itertuples():
            p,part=position(q)
            move=p.diff();move.iloc[0]=p.iloc[0]
            series.loc[move.index,'daily']+=move
            series.loc[q.sell,'realized']+=q.net
            series.loc[q.buy:q.sell,'occupied']+=1
            detail.append(dict(env=env,sym=q.sym,buy=q.buy,sell=q.sell,partial_before_exit=part,weight=q.weight,net=q.net,
                               worst_close=p.min(),best_close=p.max()))
        assert series.occupied.max()<=4
        series['marked']=series.daily.cumsum();series['closed']=series.realized.cumsum()
        assert np.isclose(series.marked.iloc[-1],series.closed.iloc[-1])
        series['drawdown']=series.marked-np.maximum(0,series.marked.cummax())
        paths.append(series.rename_axis('date').reset_index().assign(env=env))
        m=series.groupby(series.index.str[:7])[['daily','realized']].sum()
        month.append(m.rename_axis('month').reset_index().assign(env=env))
        dd=series.drawdown.idxmin()
        print(env,'marked positive months',sum(m.daily>0),'equity',series.marked.iloc[-1],'DD',dd,series.drawdown.min(),'peak_date',series.loc[:dd].marked.idxmax(),
              'worst month',m.daily.idxmin(),m.daily.min(),'fallback',g.fallback.gt(0).sum(),flush=True)
        print(m.groupby(m.index.str[:4]).sum().round(3))
    csv(pd.concat(paths),'daily_path');csv(pd.concat(month),'marked_months');csv(detail,'marked_trades')
ROOT4=D.parent
if __name__=='__main__':run()
