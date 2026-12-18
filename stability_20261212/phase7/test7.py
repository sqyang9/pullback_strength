from engine7 import *
fixed={'no':dict(switch='off'),'main':{},'unfiltered':dict(switch='unfiltered'),'bull':dict(switch='bull'),'gap4':dict(gap=.04),'gap12':dict(gap=.12),'fixed3':dict(adapt=False),'two':dict(katr=2),'four':dict(katr=4),'trend':dict(trail='trend'),'supp':dict(pool='both'),'guard':dict(pool='guard'),'fast':dict(pool='both',trail='quick',fast=True)}
def batch(e,configs,name,times=('now','late','slip'),details=True,**kwargs):
    summary=[];frames=[[] for _ in range(5)]
    for label,cfg in configs.items():
        for when in times:
            a=e.walk7(**cfg,when=when,**kwargs)
            summary.append(dict(label=label,when=when,tag=e.tag,**metrics(a)))
            if details and when=='now':
                for f,g in zip(frames,a):f.append(g.assign(label=label))
    if details:
        for f,key1 in zip(frames,['trades','sales','nav','swaps','lines']):write(pd.concat(f),name+'_'+key1)
    v=pd.DataFrame(summary);write(v,name);return v
def brief(t):
    a=t[t.when=='now'].set_index('label').copy()
    for k in ['late','slip']:a[k]=t[t.when==k].set_index('label').net
    print(a['n median win months net ex3 ex25 dd stale swaps second gap x100 late slip'.split()].round(2).to_string(),flush=True)
if __name__=='__main__':brief(batch(Engine('archive'),fixed,'first'))
