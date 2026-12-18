"""Diagnostics for shortlisted hypotheses. Descriptive, not a new out-of-sample test."""
import pandas as pd, numpy as np
from signals import D,S,dates,load
from metrics import clean,ci,metrics
from simulate import inside,simulate
def robustness(d):
    d=d.copy()
    a=metrics(d,True)
    a['lo3'],a['hi3']=ci(d,3)
    a['ex25']=d[~d.buy.str.startswith('2025')].net.mean()
    a['ex3']=d.net.sort_values().iloc[:-3].mean()
    a['ex_top_pct']=d.net.sort_values().iloc[:-int(np.ceil(.01*len(d)))].mean()
    a['per_day']=d.groupby('buy').net.mean().mean()
    a['sum2025']=d.loc[d.buy.str.startswith('2025'),'net'].sum()
    a['dd_per100']=a['dd']/len(d)*100
    a['yrs_pos_40']=int((d.groupby(d.buy.str[:4]).stress.mean()>0).sum())
    a['win_by_year']=d.groupby(d.buy.str[:4]).net.mean().mean()
    a['worst_month']=d.groupby(d.buy.str[:7]).net.sum().min()
    a['buy_streak']=int(np.diff(np.flatnonzero(np.r_[True,d.sort_values(['buy','sym']).net.to_numpy()>0,True])).max()-1)
    return a

def trade_sets(tag):
    raw=pd.read_parquet(D/(tag+'_trades.parquet'))
    turn=pd.read_parquet(D/(tag+'_turn.parquet'))
    for code in ('base','turn'):
        yield code,clean(raw[raw.variant==code])
    for mode in ('base','tight','half','combo'):
        yield mode+'5',clean(turn[turn['mode']==mode])
    broad=pd.read_parquet(D/(tag+'_broad.parquet'))
    yield 'afterdry_tight',clean(broad[broad.rule=='afterdry_tight'])

def summary(tag):
    report=[]
    for key,full in trade_sets(tag):
        d=full[full.buy>=('2017' if tag=='archive' else '2024')].copy()
        report.append(dict(rule=key,**robustness(d)))
        if key in ('base','turn','combo5'):
            d.to_csv(D/(tag+'_'+key+'_detail.csv'),index=False,encoding='utf-8-sig')
        if key=='combo5':
            print(tag,'anchor risk',1/d.fee.max(),1/d.fee.min(),'worst',d.net.min(),'day1break',d.day1_break.mean())
            print('by wait',d.groupby('wait').net.agg(['size','mean']))
    r=pd.DataFrame(report)
    print(tag,r[['rule','n','avg','cost40','win','per_day','ex25','ex3','ex_top_pct','lo3','hi3','yrs_pos_40','buy_streak','total']].round(3).to_string(index=False))
    r.to_csv(D/(tag+'_checks.csv'),index=False)

def source_comparison():
    syms={p.stem for p in (D/'archive').glob('*.npy')}&{p.stem for p in (D/'factor').glob('*.npy')}
    def trim(tag):
        e=pd.read_parquet(D/(tag+'_events.parquet'))
        return e[e.sym.isin(syms)&e.d1.between('2024-02-01','2026-07-31')]
    a,b=trim('archive'),trim('factor')
    cmp=a.merge(b,on=['sym','d0','d1'],how='outer',indicator=True)
    cmp[['sym','d0','d1','_merge','pivot_x','pivot_y']].to_csv(D/'source_signals.csv',index=False)
    print('common universe',len(syms),len(a),len(b),cmp._merge.value_counts())
    for rule in ['base','combo5']:
        u,v=[dict(trade_sets(t))[rule] for t in ('archive','factor')]
        u,v=[f[f.sym.isin(syms)&f.d1.between('2024-02-01','2026-07-31')] for f in (u,v)]
        pair=u.merge(v,on=['sym','d0','d1','buy'])
        print('common entries',rule,len(u),len(v),len(pair),u.net.mean(),v.net.mean(),pair.net_x.mean(),pair.net_y.mean())

def hour(sym):
    path=D.parents[2]/'kdata/parquet/hour/none'/('SH' if sym[0]=='6' else 'SZ')/(sym+'.parquet')
    if not path.is_file():return None
    h=pd.read_parquet(path,columns=['datetime','open','high','low','close'])
    h.index=pd.to_datetime(h.datetime).dt.strftime('%Y-%m-%d')
    h.index.name='session'
    return h

def execution(tag):
    # All potential signals including those outside the original opening band.
    e=pd.read_parquet(D/(tag+'_events.parquet'))
    out=[]; diag=[]
    for sym,g in e.groupby('sym'):
        x=load(tag,sym)
        day,o,h,l,c,v,raw=x
        ds=dates(day)
        hourly=None
        for z in g.itertuples():
            j=z.j
            p=z.pivot
            if j+60>=len(c):continue
            for k in range(j+1,j+6):
                if l[k]<p:break
                if not(c[k]>c[k-1] and inside(c[k],p,z.close_t0)): continue
                b=k+1
                if ds[b]<('2017' if tag=='archive' else '2024'):break
                for scenario in ['open','slip','hour']:
                    slip=0 if scenario=='open' else .001
                    entry=o[b]
                    status='price_outside'
                    if scenario=='hour':
                        if ds[b]<'2023': continue
                        if hourly is None:hourly=hour(sym)
                        if hourly is None or ds[b] not in hourly.index:
                            diag.append((scenario,ds[b],'missing'));continue
                        bars=hourly.loc[[ds[b]]].sort_values('datetime')
                        scale=c[b]/raw[b]
                        if (len(bars)!=4 or list(bars.datetime.dt.strftime('%H:%M'))!=['10:30','11:30','14:00','15:00']
                            or abs(bars.open.iloc[0]*scale-o[b])>.001*o[b]):
                            diag.append((scenario,ds[b],'mismatch')); continue
                        if bars.low.iloc[0]*scale<p or not inside(bars.close.iloc[0]*scale,p,z.close_t0):
                            diag.append((scenario,ds[b],'hour_filter'));continue
                        entry=bars.open.iloc[1]*scale
                    if not inside(entry,p,z.close_t0) or not inside(entry*(1+slip),p,z.close_t0):
                        diag.append((scenario,ds[b],status)); continue
                    y=x.copy()
                    y[1,b]=entry*(1+slip)
                    t=simulate(y,b,j+60,p,'combo')
                    # 10 bp sale slippage applies to gross sale proceeds, including the partial sale.
                    net=t['gross']-.002*t['fee']-slip*(t['fee']+t['gross'])
                    out.append(dict(scenario=scenario,buy=ds[b],sell=ds[t['sell']],sym=sym,d0=z.d0,d1=z.d1,
                                    turn=ds[k],net=net,stress=net-.002*t['fee'],width=t['width']))
                    diag.append((scenario,ds[b],'matched'))
                break
    d=pd.DataFrame(out)
    quality=pd.DataFrame(diag,columns=['scenario','buy','status'])
    print(tag,'hour coverage',quality[quality.scenario=='hour'].status.value_counts().to_dict())
    cleaned=[]
    for scenario,g in d.groupby('scenario'):
        a=clean(g)
        cleaned.append(a)
        late=a[a.buy>='2023']
        print(tag,scenario,len(a),a.net.mean(),len(late),late.net.mean(),late.groupby(late.buy.str[:4]).net.mean().round(3).to_dict())
        if scenario=='open':
            ref=dict(trade_sets(tag))['combo5']
            ref=ref[ref.buy>=('2017' if tag=='archive' else '2024')]
            assert len(a)==len(ref) and np.allclose(ref.net,a.net)
    pd.concat(cleaned).to_csv(D/(tag+'_execution.csv'),index=False)
    quality.to_csv(D/(tag+'_execution_quality.csv'),index=False)
if __name__=='__main__':
    for t in ('archive','factor'): summary(t)
    source_comparison()
    for t in ('archive','factor'): execution(t)
