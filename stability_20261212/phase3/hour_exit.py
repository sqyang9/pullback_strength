from replay import *
from score import csv,capped,assess
def calc(x,b,end,t,p,e,bars,method):
    day,o,h,l,c,v,rc=x
    target=e+(e-p)*(2 if method=='G' else 1)
    qty=.5 if method=='G' else 2/3
    left=1.;revenue=0.;stop=p;peak=e;pending=''
    missing=0
    for k in range(b,len(day)):
        if pending:
            if v[k]<=0 or (h[k]<=l[k] and c[k]<c[k-1]):
                pending='locked';continue
            return k,revenue+left*o[k],pending,missing,left
        for m in range(t if k==b else 0,4):
            op,hi,lo,cl,_=bars[4*k+m]
            fallback=not np.isfinite(op+hi+lo+cl)
            if fallback:
                # If a bar is missing, revert conservatively to daily extremes and postpone
                # the rest of the intraday decisions on this day. Retain earlier fills.
                op,hi,lo,cl=o[k],h[k],l[k],c[k]
                missing+=1
            if lo<stop:
                if k==b:pending='entry_break';break
                if v[k]<=0 or (h[k]<=l[k] and c[k]<c[k-1]):pending='locked';break
                return k,revenue+left*min(stop,op),'trail' if stop>p else 'stop',missing,left
            if k>=end and (m==3 or fallback):
                if v[k]<=0 or (h[k]<=l[k] and c[k]<c[k-1]):pending='locked';break
                return k,revenue+left*c[k],'time',missing,left
            if left==1. and k>b and hi>=target and (not fallback or m==0):
                revenue+=qty*target;left-=qty
            if method=='G':
                peak=max(peak,cl);stop=max(p,.92*peak)
            if fallback:break
        if method=='H':
            peak=max(peak,c[k]);stop=max(p,.85*peak)
    raise ValueError('missing horizon')

def main():
    tags=['archive','factor']
    data={};rows={tag:[] for tag in tags}
    for tag in tags:
        f=pd.read_parquet(D/(tag+'.parquet'))
        data[tag]={sym:g for sym,g in f[f['style']=='base'].groupby('sym')}
    symbols=sorted(set.union(*(set(t.keys()) for t in data.values())))
    hashes=pd.read_csv(D/'hour_hash.csv',dtype=str).set_index('sym').sha256.to_dict()
    with ThreadPoolExecutor(4) as pool:
        for start in range(0,len(symbols),100):
            syms=symbols[start:start+100]
            for sym,raw in zip(syms,pool.map(lambda sym:readhour(sym,nday('2026-12-11')),syms)):
                if raw is not None:assert raw[-1]==hashes[sym]
                for tag in tags:
                    if sym not in data[tag]:continue
                    x=load(tag,sym)
                    bars,good,dry,matched=aligned(x,raw,Counter())
                    day=x[0]
                    for z in data[tag][sym].itertuples(index=False):
                        b=int(np.searchsorted(day,nday(z.buy)))
                        end=int(np.searchsorted(day,nday(z.d1)))+60
                        for style in ['daily','G','H']:
                            if style=='daily':
                                u,net,reason,part,px=sell(x,b,end,z.pivot,z.price,'combo',z.pivot*.9 if z.entry_break else z.pivot)
                                missing=0;partial=part>=0
                            else:
                                u,y,reason,missing,left=calc(x,b,end,z.t,z.pivot,z.price,bars,style)
                                partial=left<1.
                                px=y*.999;net=(px-1.002*z.price)/(z.price-z.pivot)
                            rows[tag].append(dict(z._asdict(),style=style,hold=u-b+1,sell=str(np.datetime64(int(day[u]),'D')),net=net,
                              stress=net-.002/z.width,partial=partial,proceeds=px,reason=reason,missing=missing,clean=z.clean and matched[b:u+1].all()))
            if start%1000==0:print('hourly',start,flush=True)
    out=[];yr=[]
    for tag in tags:
        df=pd.DataFrame(rows[tag])
        df.to_parquet(D/('exit_'+tag+'.parquet'),index=False)
        assert (df.sell>df.buy).all()
        for start in ([2023,2024] if tag=='archive' else [2024]):
            for (rule,style),g in df[(df.buy>=str(start))&(df.d0.ge(str(start))|df.rule.isin(['A','B','W']))&(df.d1>=str(start))].groupby(['rule','style']):
                for cap in [False,True]:
                    a=capped(g) if cap else g
                    key=dict(source=tag,start=start,rule=rule,style=style,cap=cap)
                    metrics,_=assess(a,start)
                    out.append(dict(**key,**metrics,missing=(a.missing>0).sum()))
                    for y,q in a.groupby(a.buy.str[:4]):
                        yr.append(dict(**key,year=y,n=len(q),days=q.buy.nunique(),win=(q.net>0).mean(),net=q.net.sum(),avg=q.net.mean(),stress=q.stress.mean()))
    csv(out,'exit_summary');csv(yr,'exit_annual')
    z=pd.DataFrame(out)
    print(z[(z.start==2023)&~z.cap][['rule','style','n','win','streak','dry','positive','net','cost40','ex25','lower','upper','missing','clean_n','clean_avg']].round(3).to_string(index=False))
if __name__=='__main__':main()
