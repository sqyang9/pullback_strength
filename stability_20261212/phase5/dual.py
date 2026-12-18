from check import *
def keydate(q):return q.sym,q.buy,q.d0
def agree():
    common=set.intersection(*[{keydate(q) for q in F[(F.source==t)&F['first']&(F.t==0)&(F.morning>=.4)&(F.d0>='2024-01-01')].itertuples()} for t in ['archive','factor']])
    a=[]
    for name in ['steady','active','spread']:
        for t in ['archive','factor']:
            for time in ['now','late','slip']:
                kw=dict(C[name],screen=lambda q:keydate(q) in common)
                st,*_=measured(kw,time,t,'2024-01-01')
                a.append(dict(label=name,tag=t,time=time,**st))
    x=pd.DataFrame(a);write(x,'agreement')
    print(x[['label','tag','time','n','days','net','ex25','ex3','2026']].round(2).to_string())
def gap():
    cal=CAL['archive'];cal=cal[(cal>='2023-01-01')&(cal<=END)]
    out=[]
    for name in ['ref','steady','active','spread']:
        a,b,c=sim(**C[name])
        seq=np.r_[-1,np.flatnonzero(np.isin(cal,a.buy)),len(cal)]
        k=np.argmax(np.diff(seq))
        begin=cal[seq[k]+1];finish=cal[seq[k+1]-1]
        pool=F[(F.source=='archive')&F.buy.between(begin,finish)]
        raw=pool[(pool.t==0)&pool['first']]
        out.append(dict(label=name,begin=begin,finish=finish,length=seq[k+1]-seq[k]-1,raw=len(raw),breadth=sum(raw.morning>=.4),attempt=sum(b.buy.between(begin,finish)),expanded=len(pool)))
    write(out,'silence');print(pd.DataFrame(out))
if __name__=='__main__':agree();gap()
