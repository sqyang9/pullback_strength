from leader import *
top=leaders()['quiet_3_0.75']
configs={'base':fixed['no'],'main':fixed['main'],'green':dict(switch='off',filt='bull',trail='tight',katr=2),
         'red5':reversal()['reversal_red_5'],'joint':top,'swap':dict(top,switch='strict'),
         'room':dict(top,basis=.10),'half':dict(top,riskbg=True),'one':dict(top,take=1.),
         'pair':dict(top,satellite=2),'trail':dict(top,katr=3),'pureDip':dict(top,pool='onlydip',filt='all')}
def run():
    stress=[];tail=[];coh=[];alls=[]
    for tag in ['archive','factor']:
        e=Engine(tag,'dip')
        if tag=='archive':
            f=batch(e,configs,'final')
            brief(f);alls.append(f.assign(period='full'))
        else:
            for key1 in ('joint','green','base','main'):
                a= e.walk7(start='2024-01-01',end='2026-12-11',**configs[key1])[0]
                g=a[a.buy>END]
                tail.append(dict(label=key1,n=len(g),ongoing=sum(g.reason=='open'),net=g.pnl.sum()))
        for name in ('joint','base','main','room','red5'):
            start=START if tag=='archive' else '2024-01-01'
            a=e.walk7(start=start,**configs[name])[0]
            for exclude,sk in [('year',{d for d in e.cal if d.startswith('2025')}),('three',set(a.nlargest(3,'pnl').buy))]:
                u=e.walk7(start=start,skip=sk,**configs[name])
                stress.append(dict(tag=tag,label=name,exclude=exclude,**metrics(u)))
        c=batch(e,configs,'common_'+tag,start='2024-01-01',details=False)
        alls.append(c.assign(period='matched'))
        e.simulate.cache_clear();e.price.cache_clear();del e;gc.collect()
    allx=pd.concat(alls)
    write(allx,'validation');write(tail,'tail');write(stress,'excluded')
    print(allx.query("period=='matched' and when=='now'").pivot_table(index='label',columns='tag',values=['ex25','net','stale']).round().to_string())
    print(pd.DataFrame(tail))
    print(allx[allx.label=='joint']['period tag when n net ex25 ex3 2024 2025 2026 supp_net'.split()].round(1).to_string())
if __name__=='__main__':run()
