from verify6 import *
def compare():
    sheet=[];flags=[]
    for tag in ['archive','factor']:
        e=Test(tag)
        for name in ('pure','patient'):
            for start in ([START,'2024-01-01'] if tag=='archive' else ['2024-01-01']):
                for when in ['now','late','slip']:
                    for policy in ['all','first','none']:
                        kw=variants[name]
                        a,b,l,z=e.walk(start=start,when=when,retain=policy,**kw)
                        rec=stats(a,b,l,z)
                        sheet.append(dict(label=name,tag=tag,start=start,when=when,retain=policy,**rec))
                        if when!='now' or start!=START:continue
                        x=a.set_index(['buy','sym'])
                        if policy=='all':orig=x;continue
                        same=x.index.intersection(orig.index)
                        common=orig.loc[same].pnl.sum()-x.loc[same].pnl.sum()
                        flags.append(dict(label=name,retain=policy,common=len(same),common_net=common,kept_only=len(orig)-len(same),kept_net=orig.drop(same).pnl.sum(),closed_only=len(x)-len(same),closed_net=x.drop(same).pnl.sum(),delta=orig.pnl.sum()-x.pnl.sum()))
        e.simulate.cache_clear();e.price.cache_clear();del e;gc.collect()
    f=pd.DataFrame(sheet)
    write(f,'tail_policy');write(flags,'opportunity')
    print(f[(f.start==START)&(f.when=='now')]['label retain n median win net ex3 ex25 dd stale months second stubs'.split()].round(2).to_string())
    print(pd.DataFrame(flags).round(2).to_string())
    w=f[(f.start=='2024-01-01')&(f.when=='now')]
    print(w.pivot_table(index=['label','retain'],columns='tag',values=['ex25','net']).round().to_string())
    protected()
if __name__=='__main__':compare()
