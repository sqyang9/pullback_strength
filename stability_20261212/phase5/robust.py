from frequency import *
def measured(kw,time,tag='archive',start='2023-01-01',end=END):
    a,b,c=sim(tag=tag,start=start,end=end,time=time,**kw)
    t,z=stats(a,b,c,tag,start,end,kw['mode'],time)
    return t,z,a,b
if __name__=='__main__':
    out=[]
    for room in [2,6]:
        for threshold in [2,3,4]:
            for breadth,center,mode in [(.4,.0125,'trim'),(.35,.0125,'trim'),(.45,.0125,'trim'),(.4,.01,'trim'),(.4,.015,'trim'),(.4,.0125,'trim2'),(.4,.0125,'trim6')]:
                kw=dict(settings(room,breadth,center,mode=mode),threshold=threshold)
                for time in ['now','late','slip','split']:
                    t,*_=measured(kw,time)
                    out.append(dict(room=room,threshold=threshold,breadth=breadth,center=center,mode=mode,time=time,**t))
    x=pd.DataFrame(out)
    write(x,'sensitivity')
    ix='room threshold breadth center mode'.split()
    a=x[x.time=='now'].set_index(ix)
    for t in ['late','slip','split']:a[t]=x[x.time==t].set_index(ix).net
    print(a.iloc[::7]['n days median win streak used net ex3 ex25 dd stale months_pos late slip split 2023 2024 2025 2026'.split()].round(2).to_string())
    print(a.reset_index().groupby(['room','threshold'])[['net','ex3','stale','late','slip']].agg(['min','median','max']).round(2).to_string())
