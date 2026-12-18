from session7 import *
final={'early':plans7['active'],'delayed':plans7['bounce'],'rotate':plans7['rotate'],'delayedSwitch':dict(plans7['bounce'],switch='strict'),'long':plans7['replace']}
timings={'early':'greenPM','rotate':'greenPM','delayed':'green14','delayedSwitch':'green14','long':'greenPM'}
def produce():
    output=[];ext=[];sens=[];monthly=[];files=[[] for _ in range(5)]
    for tag in ('archive','factor'):
        e=Engine(tag,'dip')
        start=START if tag=='archive' else '2024-01-01'
        for k,cfg in final.items():
            for end in (END,e.cal[-1]):
                u=e.walk7(**cfg,when=timings[k],start=start,end=end)
                st=metrics(u)
                add=u[0][u[0].buy>END]
                ext.append(dict(label=k,tag=tag,end=end,tail_n=len(add),tail_pnl=add.pnl.sum(),post=u[2].loc[u[2].day>END,'change'].sum(),**st))
                if end!=END:continue
                m=audit(u,k)
                if tag=='archive':
                    monthly.append(m)
                    for r,g in zip(files,u):r.append(g.assign(label=k))
                    for rule,days in [('exclude3',set(u[0].nlargest(3,'pnl').buy)),('exclude25',set(d for d in e.cal if d.startswith('2025')))]:
                        sens.append(dict(label=k,rule=rule,**metrics(e.walk7(**cfg,when=timings[k],skip=days))))
            if k in ('early','delayed'):
                for dt in ([START,'2024-01-01'] if tag=='archive' else ['2024-01-01']):
                    for t in ['breadth0.55','breadth0.60','breadth0.65','laterCost','greenPM','green14','lag','doubled']:
                        st=metrics(e.walk7(**cfg,start=dt,when=t))
                        output.append(dict(label=k,tag=tag,start=dt,clock=t,**st))
        e.price.cache_clear();del e;gc.collect()
    for r,k in zip(files,['trades','sales','nav','swaps','lines']):write(pd.concat(r),'decision_'+k)
    write(pd.concat(monthly),'decision_months')
    write(sens,'decision_skip');write(ext,'decision');write(output,'clock')
    print(pd.DataFrame(ext)['label tag end n median closed_win months net ex3 ex25 dd stale swaps tail_n tail_pnl'.split()].round(2).to_string(index=False))
    x=pd.DataFrame(output);print(x[x.start==START]['label clock n median closed_win months net stale'.split()].round(3).to_string(index=False))
    protected()
if __name__=='__main__':produce()
