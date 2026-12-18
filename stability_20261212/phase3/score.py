"""Trade and calendar metrics: an empty month counts, sales are recognized at final exit."""
from inputs import *
from collections import defaultdict
def csv(tab,name):
    pd.DataFrame(tab).to_csv(D/(name+'.csv'),encoding='utf-8-sig',float_format='%.8f',index=False)
def runlen(vec):
    return int(np.diff(np.flatnonzero(np.r_[True,~np.array(vec,dtype=bool),True])).max()-1)
def capped(g,seed=0):
    # Fixed, symbol-neutral tie break at each open. List is produced by a shadow book independent of capacity.
    key={s:hashlib.sha256((str(seed)+'/'+s).encode()).hexdigest() for s in g.sym.unique()}
    z=g.assign(priority=g.sym.map(key)).sort_values(['buy','t','priority','d0'])
    held=[]
    kept=[]
    for r in z.drop_duplicates('buy').itertuples():
        held=[d for d in held if d>=r.buy]
        if len(held)>=4:continue
        kept.append(r.Index);held.append(r.sell)
    return g.loc[kept]
def assess(g,start,need_ci=True):
    months=pd.period_range(str(start)+'-01','2026-07',freq='M').astype(str)
    q=g.sort_values(['sell','sym','buy'])
    r=q.net
    b=g.groupby(g.buy.str[:7])
    s=q.groupby(q.sell.str[:7])
    matrix=pd.DataFrame({'n':b.size(),'days':b.buy.nunique(),'net':b.net.sum(),'win':b.net.apply(lambda f:(f>0).sum()),
                         'sells':s.size(),'good':s.net.apply(lambda f:(f>0).sum()),'realized':s.net.sum()}).reindex(months,fill_value=0).fillna(0)
    out=dict(n=len(q),win=(r>0).mean(),n3=(r>=3).sum(),streak=runlen(r<0),med=matrix.n.median(),days=matrix.days.median(),
             empty=(matrix.n==0).sum(),dry=(matrix.good==0).sum(),longest=runlen(matrix.good==0),positive=(matrix.realized>0).sum(),
             avg=r.mean(),net=r.sum(),cost40=q.stress.mean(),ex1=r.sum()-r.max(),all_days=g.buy.nunique(),
             wavg=r[r>0].mean(),lavg=r[r<0].mean(),break0=q.entry_break.mean(),width=q.width.mean(),duration=q.hold.median(),
             share2025=r[q.buy.str.startswith('2025')].sum(),ex25=r[~q.buy.str.startswith('2025')].sum(),
             ex25avg=r[~q.buy.str.startswith('2025')].mean(),ex25stress=q.loc[~q.buy.str.startswith('2025'),'stress'].mean(),
             clean_avg=q.loc[q.clean,'net'].mean(),clean_n=q.clean.sum(),ex_best_year=r.sum()-q.groupby(q.buy.str[:4]).net.sum().max(),
             yrs_pos=(q.groupby(q.buy.str[:4]).net.sum()>0).sum(),worst=r.min())
    if need_ci:
        n=len(months)
        ix=np.random.default_rng(20261212).integers(0,n,(5000,(n+2)//3))
        ix=((ix[:,:,None]+np.arange(3))%n).reshape(5000,-1)[:,:n]
        a=matrix.net.to_numpy()[ix].sum(1);b=matrix.n.to_numpy()[ix].sum(1)
        out['lower'],out['upper']=np.quantile(a[b>0]/b[b>0],[.025,.975])
    return out,matrix
def compare():
    agg=[];yr=[];mth=[]
    for tag in ('archive','factor'):
        full=pd.read_parquet(D/(tag+'.parquet'))
        for start in ([2023,2024] if tag=='archive' else [2024]):
            for (rule,style),g in full[(full.buy>=str(start))&(full.d0.ge(str(start))|full.rule.isin(['A','B','W']))&(full.d1>=str(start))].groupby(['rule','style']):
                for cap in (False,True):
                    a=capped(g) if cap else g
                    key=dict(source=tag,start=start,rule=rule,style=style,cap=cap)
                    out,mt=assess(a,start)
                    agg.append(dict(**key,**out))
                    mth.append(mt.rename_axis('month').reset_index().assign(**key))
                    for y,q in a.groupby(a.buy.str[:4]):
                        yr.append(dict(**key,year=y,n=len(q),days=q.buy.nunique(),win=(q.net>0).mean(),net=q.net.sum(),avg=q.net.mean(),
                              stress=q.stress.mean(),n3=(q.net>=3).sum(),ex1=q.net.sum()-q.net.max()))
    csv(agg,'summary');csv(yr,'annual');csv(pd.concat(mth,ignore_index=True),'monthly')
    tab=pd.DataFrame(agg)
    z=tab[(tab.start==2023)&~tab.cap]
    print(z[['rule','style','n','med','days','win','streak','dry','positive','net','avg','cost40','ex25','yrs_pos','lower','upper']].round(3).to_string(index=False))
    print(tab[(tab.start==2023)&tab.cap&(tab['style'].isin(['base','combo']))][['rule','style','n','win','days','net','avg','ex25','streak']].round(3).to_string(index=False))
if __name__=='__main__':compare()
