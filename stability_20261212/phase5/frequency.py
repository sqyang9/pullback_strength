from study import *
extend()
def settings(room=0,breadth=.4,center=.0125,alloc='eight',pool='base',mode='trim'):
    return dict(screen=lambda q:q.morning>=breadth,orderer=lambda a:sorted(a,key=lambda q:(abs(q.hour_ret-center),key(q.sym))),room=room,allocation=alloc,pool=pool,mode=mode)
if __name__=='__main__':
    out=[]
    for pool in ['base','noon','repeat','both']:
        for room in [0,2,4,6]:
            for time in ['now','late','slip','split']:
                kw=settings(room=room,pool=pool)
                a,b,c=sim(**kw,time=time)
                t,z=stats(a,b,c,'archive','2023-01-01',END,'trim',time)
                out.append(dict(pool=pool,room=room,time=time,**t))
    x=pd.DataFrame(out)
    write(x,'frequency')
    a=x[x.time=='now'].set_index(['pool','room'])
    for t in ['late','slip','split']:a[t]=x[x.time==t].set_index(['pool','room']).net
    print(a['n days median empty win streak used net ex3 ex25 dd stale months_pos late slip split'.split()].round(2).to_string())
