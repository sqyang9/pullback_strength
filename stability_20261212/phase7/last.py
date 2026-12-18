from quota7 import *
test={'classic':configs['base'],'switch':configs['main'],'active':profile()['vacant_0.1'],'active8':profile()['vacant_0.08'],'two':profile()['2_0.08'],
      'runner':dict(profile()['vacant_0.1'],trail='runner'),'runner8':dict(profile()['vacant_0.08'],trail='runner'),
      'switch2':dict(profile()['vacant_0.1'],switch='strict'),'thin':dict(profile()['vacant_0.1'],extra_weight=.0625)}
def run():
    rows=[];tails=[];stresses=[]
    for tag in ['archive','factor']:
        e=Engine(tag,'dip')
        if tag=='archive':
            t=batch(e,test,'chosen');brief(t);rows.append(t.assign(period='full'))
            for key1,conf in test.items():
                g=e.walk7(**conf)[0]
                for name,exclude in [('3days',set(g.nlargest(3,'pnl').buy)),('year',{d for d in e.cal if d.startswith('2025')})]:
                    stresses.append(dict(label=key1,exclude=name,**metrics(e.walk7(skip=exclude,**conf))))
        else:
            for key1,conf in test.items():
                a=e.walk7(start='2024-01-01',end='2026-12-11',**conf)[0]
                g=a[a.buy>END]
                tails.append(dict(label=key1,n=len(g),open=sum(g.reason=='open'),net=g.pnl.sum()))
        for agree in (False,True):
            c=batch(e,test,tag+'_agree'+str(agree),start='2024-01-01',agree=agree,details=False)
            rows.append(c.assign(period='agree' if agree else 'matched'))
        e.price.cache_clear();del e;gc.collect()
    x=pd.concat(rows)
    write(x,'checked');write(tails,'recent');write(stresses,'exclude7')
    print(x.query("when=='now' and period!='full'").pivot_table(index='label',columns=['tag','period'],values=['ex25','net']).round().to_string())
    print(pd.DataFrame(tails).round().to_string())
if __name__=='__main__':run()
