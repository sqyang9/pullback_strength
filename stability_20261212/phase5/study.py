from variants import *
from explore import *
from book import key
def slow(a):return sorted(a,key=lambda q:(q.rs60,key(q.sym)))
def norm(a):return sorted(a,key=lambda q:(abs(q.hour_ret-.0125),key(q.sym)))
def rank(a):
    terms=[lambda q:q.rs60,lambda q:abs(q.hour_ret-.0125),lambda q:q.plan_width]
    return sorted(a,key=lambda q:(sum(f(z)<f(q) for z in a for f in terms),key(q.sym)))
def screen(r,m):
    return lambda q: q.rs60<r and q.morning>=m
orderers={'slow':slow,'norm':norm,'balanced':rank,'mix':None}
if __name__=='__main__':
    extend();out=[]
    for r,m in [(9,0),(9,.4),(.2,0),(.2,.4),(.3,.4)]:
        for alloc in ['four','eight','one']:
            for o,fun in orderers.items():
                for mode in ['H','trim']:
                    for time in ['now','late','slip','split']:
                        t=runone(screen(r,m),'base',alloc,mode,time,orderer=fun)
                        out.append(dict(label=f'{r}_{m}_{o}',pool='base',alloc=alloc,mode=mode,time=time,**t))
    x=pd.DataFrame(out)
    write(x,'study')
    a=concise(x)
    print(a[(a.stale<581)&(a.days>154)&(a.late>0)&(a.ex3>0)].sort_values('stale').head(25).to_string())
    print(a[(a.index.get_level_values(2)=='eight')&(a.index.get_level_values(3)=='H')].to_string())
