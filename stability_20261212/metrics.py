from signals import D,S,np,pd
import sys
NAMES={'base':'原规则','breadth60':'过半在60日线上','breadth20':'过半在20日线上',
       'both':'长短宽度均过半','improve':'短期宽度改善','relative':'个股60日强于中位数',
       'sector':'强行业（静态映射）','trend':'个股均线多头','mix':'双宽度与个股相对强势',
       'all3':'双宽度、个股与行业强势','turn':'等待转强','stall':'五日无进展退出',
       'ma10':'跌破十日线退出','tight':'最高收盘回撤8%','protect':'收盘达到2R后保本',
       'half':'2R减半','retry':'半风险再试一次','daily':'同日等权合并'}
def variants(df):
    b=df[df.variant=='base'].copy()
    yield 'base',b
    long=b.m60>.5
    short=b.m20>.5
    rs=b.ret60>b.median60
    sector=b.sector.eq(True)
    for label,mask in [('breadth60',long),('breadth20',short),('both',long&short),('improve',b.improve.eq(True)),
                       ('relative',rs),('trend',b.trend),('mix',long&short&rs),
                       ('sector',sector),('all3',long&short&rs&sector)]:
        yield label,b.loc[mask]
    for key in ('turn','stall','ma10','tight','protect','half','retry'):
        yield key,df[df.variant==key]

def clean(a):
    # One open idea per symbol per variant, accepting the first anchor in date order.
    busy={}
    take=[]
    for e in a.sort_values(['buy','sym','d0']).itertuples():
        if busy.get(e.sym,'')>=e.buy: continue
        busy[e.sym]=e.sell
        take.append(e.Index)
    return a.loc[take].copy()

def ci(d,block=1):
    if len(d)<2: return np.nan,np.nan
    z=d.groupby(d.buy.str[:7]).net.agg(['sum','size'])
    z=z.reindex(pd.period_range(z.index.min(),z.index.max(),freq='M').astype(str),fill_value=0)
    r=np.random.default_rng(20261212)
    ix=r.integers(0,len(z),(4000,(len(z)+block-1)//block))
    if block>1:
        ix=((ix[:,:,None]+np.arange(block))%len(z)).reshape(len(ix),-1)[:,:len(z)]
    n=z['size'].to_numpy()[ix].sum(axis=1)
    v=z['sum'].to_numpy()[ix].sum(axis=1)
    return np.quantile(v[n>0]/n[n>0],[.025,.975])

def metrics(data,do_ci=False):
    if data.empty: return dict(n=0)
    d=data.sort_values(['sell','sym','buy'])
    y=d.groupby(d.buy.str[:4]).net.mean()
    v=d.net.to_numpy()
    c=np.r_[0.,v.cumsum()]
    loss=np.flatnonzero(np.r_[True,v>0,True])
    low,high=ci(d) if do_ci else (np.nan,np.nan)
    return dict(n=len(v),avg=v.mean(),cost40=d.stress.mean(),total=v.sum(),median=np.median(v),
                win=(v>0).mean(),big=(v>=3).sum(),worst=v.min(),positive_years=(y>0).sum(),
                worst_year=y.min(),streak=int(np.diff(loss).max()-1),dd=(np.maximum.accumulate(c)-c).max(),
                exbest=(v.sum()-v.max())/(len(v)-1) if len(v)>1 else np.nan,
                low=low,high=high,days=d.buy.nunique(),loss_gt1_5=(v<-1.5).mean())

def assess(lo,hi,agg):
    return bool(min(lo['n'],hi['n'])>=100 and min(lo['avg'],lo['cost40'],hi['avg'],hi['cost40'],
                lo['exbest'],hi['exbest'],agg['low'])>0 and hi['positive_years']>=3)
def study(tag,items,prefix=''):
    summaries=[]; annual=[]; display=[]
    for label,data in items:
        d=clean(data)
        if not len(d): continue
        period={'early':d[(d.buy<'2017')&(d.sell<'2017')],
                'develop':d[(d.buy>='2017')&(d.sell<'2023')],
                'late':d[d.buy>='2023'],'recent':d[d.buy>='2017']}
        if tag=='factor': period={'parallel':d[d.buy>='2024']}
        stats={}
        for name,a in period.items():
            m=metrics(a,True)
            stats[name]=m
            summaries.append(dict(rule=label,period=name,**m))
        for year,g in d.groupby(d.buy.str[:4]):
            annual.append(dict(rule=label,year=year,**metrics(g)))
        can=tag=='archive' and assess(stats['develop'],stats['late'],stats['recent'])
        for r in summaries:
            if r['rule']==label:r['pass_gate']=can
        a=stats.get('recent',stats.get('parallel'))
        if a['n']:
            display.append([label,*[round(v.get('avg',0),3) for v in stats.values()],
                            a['n'],round(a['cost40'],3),a['positive_years'],a['big'],a['streak'],round(a['dd'],1),
                            round(a['low'],3),round(a['high'],3),can])
    pd.DataFrame(summaries).to_csv(D/(tag+prefix+'_summary.csv'),index=False)
    pd.DataFrame(annual).to_csv(D/(tag+prefix+'_annual.csv'),index=False)
    if display: print(pd.DataFrame(display,columns=['rule',*period,'n','40bp','years+','3R','streak','DD','low','high','pass']).to_string(index=False))
if __name__=='__main__':
    for tag in sys.argv[1:] or ['archive','factor']:
        df=pd.read_parquet(D/(tag+'_trades.parquet'))
        study(tag,variants(df))
        r=clean(df[df.variant=='retry'])
        r=r[(r.buy>='2017')&r.second.eq(True)]
        print('retry',len(r),(r.second_gross-.002*r.second_fee).mean())
