from quality7 import *
params=samples()['normal_bounce']
frozen={'frozen':params,'change':dict(params,switch='strict'),'core':dict(params,pool='base'),
        'near':dict(params,style='near'),'far':dict(params,style='far'),'dynamic':dict(params,switch='patient')}
def run():
    frames=[[] for _ in range(5)];result=[];omit=[];months=[];unc=[]
    for tag in ['archive','factor']:
        e=Engine(tag,'dip')
        for start in ([START,'2024-01-01'] if tag=='archive' else ['2024-01-01']):
            for name,cfg in frozen.items():
                for when in (['greenPM','lag','doubled','now','green14'] if name in ['frozen','change'] else ['greenPM']):
                    for end in ([END,e.cal[-1]] if when=='greenPM' and name in ['frozen','change'] else [END]):
                        u=e.walk7(start=start,end=end,when=when,**cfg)
                        s=metrics(u)
                        a,l,z,r,b=u
                        recent=a[a.buy>END]
                        result.append(dict(label=name,start=start,end=end,tag=tag,when=when,new_n=len(recent),new_pnl=recent.pnl.sum(),post=z[z.day>END].change.sum(),**s))
                        if end!=END or when!='greenPM':continue
                        m=audit(u,name)
                        if start==START:
                            for f,df in zip(frames,u):f.append(df.assign(label=name))
                            months.append(m)
                        if name=='frozen':
                            for kind,ex in [('year',{t for t in e.cal if t.startswith('2025')}),('three',set(a.nlargest(3,'pnl').buy))]:
                                omit.append(dict(tag=tag,start=start,kind=kind,**metrics(e.walk7(start=start,when=when,skip=ex,**cfg))))
                            N=len(m);idx=(np.random.default_rng(27).integers(0,N,(10000,(N+2)//3,1))+np.arange(3))%N
                            lo,hi=np.quantile(m.pnl.values[idx.reshape(10000,-1)[:,:N]].sum(axis=1),[.025,.975])
                            unc.append(dict(tag=tag,start=start,lo=lo,hi=hi))
        e.price.cache_clear();del e;gc.collect()
    for name,df in zip(['trades','sales','nav','swaps','lines'],frames):write(pd.concat(df),'locked_'+name)
    t=pd.DataFrame(result);write(t,'locked');write(omit,'locked_omit');write(unc,'blocks');write(pd.concat(months),'locked_months')
    print(t[(t.label=='frozen')|((t.start==START)&(t.when=='greenPM'))]['label tag start end when n median closed_win months net ex3 ex25 stale dd supp_net'.split()].round(3).to_string(index=False))
    print(pd.DataFrame(unc));protected()
if __name__=='__main__':run()
