from paths import *
from book import streak,blocks
from functools import lru_cache
END='2026-07-31'
F=pd.read_parquet(D/'feed.parquet')
with open(D/'paths.pkl','rb') as fp:paths,dates=pickle.load(fp)
CAL={tag:pd.read_csv(R/(tag+'_market.csv')).date.to_numpy() for tag in ('archive','factor')}
@lru_cache(None)
def groups(tag,start,end,pool):
    g=F[(F.source==tag)&(F.d0>=start)&(F.buy<=end)]
    if pool=='base':g=g[(g.t==0)&g['first']]
    elif pool=='noon':g=g[g['first']]
    elif pool=='repeat':g=g[g.t==0]
    else:assert pool=='both'
    g=g.drop_duplicates(['buy','t','sym'])
    return [(dt,t,list(df.itertuples())) for (dt,t),df in g.groupby(['buy','t'])]
def sim(tag='archive',start='2023-01-01',end=END,pool='base',allocation='reserve',mode='H',time='now',excluded=(),seed=None,screen=None,orderer=None,room=0,clock=None,threshold=2):
    held={};rows=[];trace=[];prior='';counter=Counter()
    rng=np.random.default_rng(seed)
    for dt,t,source in groups(tag,start,end,pool):
        if dt in excluded:continue
        if clock is not None:time=clock[dt]
        if screen:
            source=[q for q in source if screen(q)]
            if not source:continue
        if dt!=prior:
            prior=dt;held={s:v for s,v in held.items() if v[0]>=dt}
            remaining=1.;attempted=set();slots=0
            initial_n=len(held);initial_r=sum(v[1] for v in held.values())
        items=[z for z in source if z.sym not in held and z.sym not in attempted]
        n=len(items)
        exposure=sum(v[1] for v in held.values())
        occupied=len(held)
        if time in ('late','split'):
            occupied=initial_n+slots
            exposure=initial_r+1-remaining
        strong=n>=2 and source[0].morning>.5
        split=allocation in ('four','eight','equal','pair','one')
        cap=8 if allocation in ('eight','equal','one') else 4
        maxn=2 if split and allocation!='one' else 1
        if allocation=='joint':allow=strong
        elif allocation=='reserve':allow=strong or occupied<2
        elif allocation=='all':allow=True
        elif allocation=='equal':allow=True
        elif allocation=='pair':allow=strong or occupied<2
        else:allow=strong or exposure<threshold
        weight=(.5 if strong or allocation=='equal' else .25) if split else (1. if strong or allocation=='all' else .5)
        count=max(0,min(cap-occupied,maxn-slots,(2 if strong and split else 1),int(min(remaining,4-exposure)/weight)))
        if room and occupied+2>cap-room:count=min(count,1)
        if not allow:count=0
        if seed is None:order=orderer(items) if orderer else arrangement(items,'mix')
        else:order=sorted(items,key=lambda z:rng.random())
        choices=order[:count]
        counter['raw']+=len(source)
        counter['blocked']+=len(source)-n
        counter['gate']+=n if not allow else 0
        counter['capacity']+=n if allow and not count else 0
        counter['rank']+=n-len(choices) if allow and count else 0
        for q in choices:
            attempted.add(q.sym);remaining-=weight;slots+=1
            assert remaining>=0
            p=paths[q.Index,time,mode]
            trace.append((q.Index,dt,t,q.sym,n,strong,weight,p is not None))
            if not p:continue
            size=weight*p['risk']
            held[q.sym]=(p['sell'],size)
            assert len(held)<=cap and sum(a[1] for a in held.values())<=4
            rows.append((q.Index,dt,t,q.sym,p['sell'],size,p['net']*size,(p['net']-.002*p['fee'])*size,
                         p['why'],p['part'],strong,len(held),sum(a[1] for a in held.values())))
    a=pd.DataFrame(rows,columns='id buy t sym sell weight net stress why partial strong positions risk'.split())
    b=pd.DataFrame(trace,columns='id buy t sym eligible strong weight fill'.split())
    assert len(b)+sum(counter[k] for k in ['blocked','gate','capacity','rank'])==counter['raw']
    return a,b,counter
def curve(a,tag,start,end,mode,time):
    cal=CAL[tag]
    days=cal[(cal>=start)&(cal<=end)]
    ix={d:i for i,d in enumerate(days)}
    step=np.zeros(len(days))
    for i,w in zip(a.id,a.weight):
        v=paths[i,time,mode]['series']
        changes=np.diff(v,prepend=0)*w
        for d,ch in zip(dates[i],changes):
            if d<=end:step[ix[d]]+=ch
    nav=np.cumsum(step)
    dd=nav-np.maximum.accumulate(np.r_[0,nav])[1:]
    highs=np.flatnonzero(np.diff(np.maximum.accumulate(np.r_[0,nav]))>1.e-8)
    marks=np.r_[-1,highs,len(nav)]
    intervals=np.diff(marks)-1
    j=np.argmax(intervals)
    z=pd.DataFrame({'date':days,'change':step,'nav':nav,'dd':dd})
    m=z.groupby(z.date.str[:7]).change.sum()
    return dict(dd=-dd.min(),stale=int(intervals[j]),peak=days[max(0,marks[j])],recovery=days[marks[j+1]] if marks[j+1]<len(nav) else '未恢复',
                final=nav[-1],months_pos=sum(m>1e-8),worst_month=m.min()),z
def stats(a,b,counts,tag,start,end,mode,time):
    q=a.sort_values(['sell','sym'])
    months=pd.period_range(start[:7],end[:7],freq='M').astype(str)
    g=a.groupby(a.buy.str[:7])
    m=pd.DataFrame({'n':g.size(),'days':g.buy.nunique(),'net':g.net.sum(),'used':g.weight.sum()}).reindex(months,fill_value=0)
    ex=a[~a.buy.str.startswith('2025')]
    r=a.net
    annual=a.groupby(a.buy.str[:4]).net.sum()
    daily=a.groupby('buy').net.sum()
    u=m[['net','used']].to_numpy()[blocks(len(m))].sum(axis=1)
    lo,hi=np.quantile(u[u[:,1]>0,0]/u[u[:,1]>0,1],[.025,.975])
    v,z=curve(a,tag,start,end,mode,time)
    return dict(**counts,attempt=len(b),failed=len(b)-len(a),n=len(a),days=a.buy.nunique(),median=m.days.median(),empty=sum(m.days==0),
        win=(r>0).mean(),streak=streak(q.net<0),used=a.weight.sum(),avg=r.sum()/a.weight.sum(),net=r.sum(),stress=a.stress.sum(),
        best=r.max(),ex1=r.sum()-r.max(),ex3=r.sort_values().iloc[:-3].sum(),exday=r.sum()-daily.max(),ex25=ex.net.sum(),
        ex25best=ex.net.sum()-ex.net.max(),pos_years=sum(annual>0),lowest_year=annual.min(),lo=lo,hi=hi,peak_n=a.positions.max(),peak_r=a.risk.max(),
        **v,**annual.to_dict()),z
def evaluate(tag,start,end,designs,times):
    result=[];curves=[];trades=[];attempts=[]
    for label,pool,alloc,mode in designs:
        for time in times:
            params=dict(tag=tag,start=start,end=end,mode=mode,time=time)
            a,b,cnt=sim(pool=pool,allocation=alloc,**params)
            info=dict(label=label,pool=pool,allocation=alloc,**params)
            st,z=stats(a,b,cnt,**params)
            result.append(dict(**info,**st))
            if time in ('now','late','split'):
                curves.append(z.assign(**info));trades.append(a.assign(**info));attempts.append(b.assign(**info))
    return pd.DataFrame(result),pd.concat(curves),pd.concat(trades),pd.concat(attempts)
DESIGNS=[('joint','base','joint','H'),('reference','base','reserve','H'),('free','base','all','H'),
         ('twopicks','base','pair','H'),('four','base','four','H'),('eight','base','eight','H'),
         ('noon4','noon','four','H'),('noon8','noon','eight','H'),('guard4','noon','four','protect'),
         ('guard8','noon','eight','protect'),('quick4','noon','four','timeout'),('quick8','noon','eight','timeout'),
         ('repeat4','repeat','four','protect'),('repeat8','repeat','eight','protect'),
         ('both4','both','four','protect'),('both8','both','eight','protect'),
         ('baseprotect','base','eight','protect'),('base4protect','base','four','protect')]
if __name__=='__main__':
    t,z,a,b=evaluate('archive','2023-01-01',END,DESIGNS,TIMES)
    for name,x in [('summary',t),('curves',z),('trades',a),('attempts',b)]:write(x,name)
    for label,old in [('joint','joint'),('reference','reserve')]:
        p=pd.read_csv(R/'phase4/daily_path.csv')
        path=z[(z.label==label)&(z.time=='now')]
        assert np.allclose(p[p.env==old].marked,path.nav,atol=1e-6)
    q=t[t.time=='now'].set_index('label')
    for k in ['late','limit','split','slip']:q[k]=t[t.time==k].set_index('label').net
    print(q['n days median win streak used net ex1 ex3 ex25 dd stale months_pos late limit split slip'.split()].round(2).to_string())
    print(q.loc['reference',['raw','gate','rank','capacity','blocked','failed']])
