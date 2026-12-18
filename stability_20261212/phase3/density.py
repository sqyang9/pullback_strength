"""Recover 10:30 signal count BEFORE looking at entry prices. Diagnostic only."""
from replay import *
from score import csv,runlen
def count(tag):
    plans=[]
    f=pd.read_parquet(D/(tag+'.parquet'))
    full=f[(f.rule=='F')&(f['style']=='base')]
    dt=pd.to_datetime(pd.read_csv(ROOT/(tag+'_market.csv')).date).to_numpy().astype('datetime64[D]').astype(int)
    cal=dict(zip(dt,dt[1:]))
    files=sorted(p.stem for p in (ROOT/tag).glob('*.npy'))
    with ThreadPoolExecutor(4) as pool:
        for a in range(0,len(files),100):
            batch=files[a:a+100]
            for sym,raw in zip(batch,pool.map(readhour,batch)):
                x=load(tag,sym)
                entries(tag,sym,x,[],cal,raw,Counter(),watch=plans)
    u=pd.DataFrame(plans,columns=['sym','buy','d0','plan_width'])
    for k in ['buy','d0']:u[k]=pd.to_datetime(u[k],unit='D').dt.strftime('%Y-%m-%d')
    u=u.sort_values(['buy','d0']).drop_duplicates(['buy','sym'],keep='first')
    # Disallow a name if the reference list already held a position at 10:30.
    blocked=set()
    for r in full.itertuples():
        for b in dt[(dt>=nday(r.buy))&(dt<=nday(r.sell))]:
            if b==nday(r.buy) and r.t>0:continue
            blocked.add((r.sym,str(np.datetime64(int(b),'D'))))
    u=u[[(r.sym,r.buy) not in blocked for r in u.itertuples()]].copy()
    u['planned']=u.groupby('buy').sym.transform('size')
    return u
def run():
    f=pd.read_csv(D/'morning_trades.csv',dtype={'sym':str})
    out=[];p=[]
    for tag in ['archive','factor']:
        u=count(tag)
        m=f[(f.source==tag)&(f['style']=='H')].copy()
        z=u.merge(m[['sym','buy','d0','net','stress','sell']],on=['sym','buy','d0'],how='left',validate='1:1')
        z['fill']=z.net.notna().astype(int)
        z[['net','stress']]=z[['net','stress']].fillna(0)
        z['risk']=z['fill']/z.planned;z['weighted']=z.net/z.planned
        z['class']=pd.cut(z.planned,[0,1,2,4,np.inf],labels=['1','2','3-4','5+'])
        z['source']=tag;p.append(z)
        print(tag,len(m),z['fill'].sum(),z.planned.max(),flush=True)
        for start in ([2023,2024] if tag=='archive' else [2024]):
            a=z[z.buy>=str(start)]
            for name,g in [('all',a),*a.groupby('class',observed=True),('3plus',a[a.planned>=3])]:
                w=g[g['fill']==1]
                days=w.groupby(w.buy.str[:7]).buy.nunique().reindex(pd.period_range(str(start)+'-01','2026-07',freq='M').astype(str),fill_value=0)
                v=g[~g.buy.str.startswith('2025')]
                rem=v[~v.buy.isin(['2024-10-14','2024-10-17'])]
                out.append(dict(source=tag,start=start,group=name,watch=len(g),n=len(w),days=w.buy.nunique(),med=days.median(),empty=(days==0).sum(),
                   win=(w.net>0).mean(),net=w.net.sum(),ex25=v.net.sum(),weighted=g.weighted.sum(),risk=g.risk.sum(),weighted25=v.weighted.sum(),
                   weighted_ex25_two_days=rem.weighted.sum(),stress_ex25_two_days=(rem.stress/rem.planned).sum(),streak=runlen(w.sort_values(['sell','sym']).net<0)))
    csv(out,'density');csv(pd.concat(p),'density_signals')
    print(pd.DataFrame(out).query("start==2023 or group=='3plus'").round(3).to_string(index=False))
if __name__=='__main__':run()
