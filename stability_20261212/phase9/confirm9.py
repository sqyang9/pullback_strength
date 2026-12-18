from review9 import *
def run():
    res=[];tr=[];logs=[];omit=[];nav=[];yr=[];weights=[];sales=[]
    specs={k:dict(riskmode=k) for k in ['guard','second','initial','resonance','either','upweight']}
    specs.update(rank=dict(rank='votes'),watch=dict(policy='contractWatch',groups=B),hold=dict(trailmode='hold'))
    for tag in ['archive','factor']:
        e=Engine(tag)
        for start in ([START,'2024-01-01'] if tag=='archive' else ['2024-01-01']):
            for label,setup in specs.items():
                cfg=dict(dict(riskmode='guard',clock='mixed',env='dryRed',policy='contract'),**setup)
                for end in [END,e.cal[-1]]:
                    for when in (['normal','late','cost'] if end==END else ['normal']):
                        meta=dict(tag=tag,start=start,end=end,clock=when,label=label)
                        u=e.walk(start=start,end=end,when=when,**cfg)
                        audit(u);a,l,z,r,b=u
                        res.append(dict(**meta,**metrics(u),missing=a.missing.sum(),risk=a.initial_risk.sum(),heavy=sum(a.budget==1500),more=sum(a.boost),extra_n=sum(a.family!='first')))
                        if when!='normal' or end!=END:continue
                        for arr,v in [(tr,a),(logs,e.log),(nav,z),(sales,l)]:arr.append(v.assign(**meta))
                        for year,h in z.groupby(z.day.str[:4]):
                            yr.append(dict(**meta,year=year,net=h.change.sum(),n=sum(a.buy.str[:4]==year)))
                        for key,drop in [('top3',set(a.nlargest(3,'pnl').buy)),('year',set(d for d in e.cal if d.startswith('2025')))]:
                            om=e.walk(start=start,end=end,when=when,skip=drop,**cfg)
                            omit.append(dict(**meta,test=key,**metrics(om)))
                        if label=='second':
                            for test,cond in [('initial',a.stage=='early'),('resonance',(a.levels>=2)&(a.dry==1)),('either',(a.stage=='early')|((a.levels>=2)&(a.dry==1)))]:
                                hit=(a.budget==1000)&cond
                                w=np.where(hit,1.5,1.)
                                w=w/w.mean()
                                delta=(w-1)*a.R
                                weights.append(dict(tag=tag,start=start,mode=test,num=hit.sum(),avgR=a[hit].R.mean(),restR=a[~hit].R.mean(),delta=delta.sum(),ex3=delta.drop(a.R.nlargest(3).index).sum()))
        del e;gc.collect()
    write(res,'check');write(omit,'omit');write(yr,'yearly');write(weights,'resized')
    for arr,name in [(tr,'test_trades'),(logs,'test_choices'),(nav,'test_nav'),(sales,'test_sales')]:write(pd.concat(arr),name)
    h=pd.DataFrame(res)
    print(h[(h.clock=='normal')&(h.end==END)&((h.tag=='factor')|(h.start==START))]['tag label n heavy closed_win months net ex3 ex25 dd stale'.split()].round(2).to_string(index=False))
    print(pd.DataFrame(weights).round(2).to_string(index=False))
    protected()
if __name__=='__main__':run()
