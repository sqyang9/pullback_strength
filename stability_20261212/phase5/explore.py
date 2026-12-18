from portfolio import *
def calm(q):return q.rs60<.20
def breadth(q):return q.morning>=.4
def steady(q):return .005<=q.hour_ret<.02
def clear(q):return q.ceiling/q.pivot>=1.07
def build_screens():
    return {k:(lambda q,conds=v:all(f(q) for f in conds)) for k,v in {
        'calm':[calm],'breadth':[breadth],'steady':[steady],'clear':[clear],
        'early':[calm,breadth],'moderate':[breadth,steady],'pair':[calm,steady],
        'early_mod':[breadth,calm,steady],'early_clear':[breadth,calm,clear]}.items()}
SC=build_screens()
def runone(sc,pool='base',alloc='eight',mode='H',time='now',tag='archive',start='2023-01-01',**kw):
    a,b,c=sim(tag,start,END,pool,alloc,mode,time,screen=sc,**kw)
    t,z=stats(a,b,c,tag,start,END,mode,time)
    return t
def concise(x):
    x=x.copy()
    a=x[x.time=='now'].set_index(['label','pool','alloc','mode'])
    for k in ['late','slip','split']:
        a[k]=x[x.time==k].set_index(['label','pool','alloc','mode']).net
    return a['n days median win streak used net ex1 ex3 ex25 dd stale months_pos late slip split'.split()].round(2)
if __name__=='__main__':
    result=[]
    for key,f in SC.items():
        for pool in ['base','repeat','both']:
            for alloc in ['four','eight','equal']:
                for time in ['now','late','slip','split']:
                    result.append(dict(label=key,pool=pool,alloc=alloc,mode='H',time=time,**runone(f,pool,alloc,'H',time)))
    x=pd.DataFrame(result)
    write(x,'explore')
    a=concise(x)
    print(a[(a.index.get_level_values(1)=='base')&(a.index.get_level_values(2)=='eight')].to_string())
    print(a[(a.days>154)&(a.late>0)&(a.stale<581)&(a.ex3>0)].to_string())
