from replay import *
from score import csv,assess,runlen
def extra(sym,tag,g,raw):
    x=load(tag,sym);day=x[0]
    bars,good,dry,matched=aligned(x,raw,Counter())
    for z in g.itertuples(index=False):
        b=np.searchsorted(day,nday(z.buy))
        end=np.searchsorted(day,nday(z.d1))+60
        p=z.pivot
        close=bars[4*b,3]
        high=bars[4*b-1,1]
        assert close>high and close>bars[4*b-1,3] and inside(close,p,z.ceiling)
        assert np.isclose(bars[4*b+1,0]*1.001,z.price)
        for style,slip,m in [('base',.001,1),('slip20',.002,1),('delay',.001,2)]:
            op=bars[4*b+m,0]
            if not np.isfinite(op) or not good[4*b:4*b+m].all() or bars[4*b:4*b+m,2].min()<p:continue
            e=op*(1+slip)
            if not (inside(op,p,z.ceiling) and inside(e,p,z.ceiling)):continue
            low=np.nanmin(np.r_[x[3,b],bars[4*b+m:4*b+4,2]])
            u,net,why,pt,px=sell(x,b,end,p,e,'base',low)
            net=(px/.999*(1-slip)-e*1.002)/(e-p)
            if style=='base':assert np.isclose(z.net,net) and day[u]==nday(z.sell)
            yield dict(z._asdict(),style=style,price=e,width=1-p/e,net=net,stress=net-.002/(1-p/e),entry_break=low<p,
                       proceeds=px/.999*(1-slip),raw_buy=e*x[6,b]/x[4,b],reason=why,t=m,hold=u-b+1,sell=str(np.datetime64(int(day[u]),'D')),
                       confirmed=close,plan_width=1-p/close)
def limited(g):
    r=np.random.default_rng(20261212)
    orders=[h.index.to_numpy() for _,h in g.sort_values(['plan_width','sym']).groupby('buy')]
    opens=g.buy.to_dict();exits=g.sell.to_dict()
    samples=np.vstack([np.r_[v[0],r.choice(v,size=100)] for v in orders]).T
    runs=[]
    for j,ids in enumerate(samples):
        active=[];keep=[]
        for n in ids:
            active=[dt for dt in active if dt>=opens[n]]
            if len(active)<4:
                active.append(exits[n]);keep.append(n)
        f=g.loc[keep];others=f[~f.buy.str.startswith('2025')]
        runs.append(dict(trial=j,n=len(f),avg=f.net.mean(),win=(f.net>0).mean(),net=f.net.sum(),ex25=others.net.sum(),
                         stress25=others.stress.sum(),med=f.groupby(f.buy.str[:7]).size().reindex(pd.period_range('2023-01','2026-07',freq='M').astype(str),fill_value=0).median(),
                         streak=runlen(f.sort_values(['sell','sym']).net<0)))
    return pd.DataFrame(runs)
def run():
    report=[];annual=[];months=[];alltr=[];cap=[];output=[]
    for tag in ['archive','factor']:
        f=pd.read_parquet(D/(tag+'.parquet'))
        q=pd.read_parquet(D/('exit_'+tag+'.parquet'))
        pick=f[(f.rule=='F')&(f.t==1)&(f['style']=='base')]
        rows=[]
        for sym,g in pick.groupby('sym'):
            rows.extend(extra(sym,tag,g,readhour(sym)))
        h=pd.DataFrame(rows)
        assert len(h[h['style']=='base'])==len(pick)
        keys=['sym','d0','buy']
        m=q[(q.rule=='F')&(q.t==1)].merge(h[h['style']=='base'][keys+['confirmed','plan_width']],on=keys,validate='m:1')
        assert len(m)==3*len(pick)
        w=pd.concat([h,m],ignore_index=True)
        w['source']=tag;alltr.append(w)
        for start in ([2023,2024] if tag=='archive' else [2024]):
            for style,g in w[w.d0>=str(start)].groupby('style'):
                key=dict(source=tag,start=start,style=style)
                z,mt=assess(g,start)
                y=g[~g.buy.str.startswith('2025')]
                per_day=g.groupby('buy').net.mean()
                bestday=g.groupby('buy').net.sum().sort_values()
                report.append(dict(**key,**z,ex3=g.net.sort_values().iloc[:-3].sum(),ex25_3=y.net.sort_values().iloc[:-3].sum(),
                   exmonth=g.net.sum()-mt.net.max(),best_day=bestday.index[-1],best_r=bestday.iloc[-1],equal_day=per_day.sum(),
                   ex25day=per_day[~per_day.index.str.startswith('2025')].sum(),ex25monthly=y.net.sum()-y.groupby(y.buy.str[:7]).net.sum().max(),
                   ex25largest=y.net.sum()-y.net.max(),ex25top=y.net.max()))
                months.append(mt.rename_axis('month').reset_index().assign(**key))
                for year,u in g.groupby(g.buy.str[:4]):
                    annual.append(dict(**key,year=year,n=len(u),days=u.buy.nunique(),win=(u.net>0).mean(),net=u.net.sum(),avg=u.net.mean(),cost40=u.stress.mean(),
                                       n3=(u.net>=3).sum(),ex1=u.net.sum()-u.net.max(),equal_day=u.groupby('buy').net.mean().sum()))
                if start==2023:
                    v=limited(g)
                    cap.append(v.assign(style=style))
                    s=v[v.trial>0]
                    output.append(dict(style=style,med_n=s.n.median(),med_days=s.med.median(),win=s.win.median(),net=s.net.median(),ex25=s.ex25.median(),
                      pos=sum(s.net>0),pos25=sum(s.ex25>0),pos25stress=sum(s.stress25>0),narrow_first_net=v.net.iloc[0],narrow_ex25=v.ex25.iloc[0]))
    csv(report,'morning_summary');csv(annual,'morning_year');csv(pd.concat(months),'morning_month')
    csv(output,'morning_cap');csv(pd.concat(cap),'morning_trials')
    a=pd.concat(alltr)
    csv(a,'morning_trades')
    u=pd.DataFrame(report)
    print(u[['source','start','style','n','days','win','streak','n3','net','ex25','ex25stress','ex25_3','ex25monthly','ex25day','lower','upper']].round(3).to_string(index=False))
    print(pd.DataFrame(output).round(3).to_string(index=False))
    v=pd.DataFrame(annual)
    print(v[(v.start==2023)&v['style'].isin(['base','G','H'])].round(3).to_string(index=False))
if __name__=='__main__':run()
