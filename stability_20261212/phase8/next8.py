from test8 import *
def options():
    c={'plain':{},'earlier':dict(clock='am'),'fill':dict(fill=True),'noonOnly':dict(groups=A,rank='core'),'firstGreen':dict(groups=B,rank='core'),
       'redOriginal':dict(env='dryRed'),'redOpen':dict(env='all',clock='mixed'),
       'strictPlus':dict(groups=B,rank='core',rule='quality'),
       'greenPlus':dict(groups=B,rank='core',rule='plus'),
       'clean':dict(groups=B,rank='core',rule='quality',env='dryRed'),
       'plus':dict(groups=B,rank='core',rule='plus',env='dryRed'),
       'loose':dict(groups=B,rank='core',rule='loose',env='dryRed'),
       'stageRank':dict(groups=B,rank='stage',rule='joint',env='dryRed'),
       'age':dict(groups=B,rule='timed',env='dryRed'),
       'zone':dict(groups=B,rule='zone',env='dryRed'),
       'safe':dict(groups=B,rule='safe',env='all'),
       'compress':dict(groups=B,env='all',rule='continuity'),
       'adjacent':dict(groups=C,rule='quality',rank='core',env='dryRed'),
       'fillPlus':dict(groups=B,rank='core',rule='plus',env='dryRed',fill=True)}
    return c
if __name__=='__main__':
    rows=[]
    for tag in ['archive','factor']:
        e=Engine(tag)
        for label,cfg in options().items():
            for budget in ('equal','stage','context','legacy'):
                out=e.walk(start=START if tag=='archive' else '2024-01-01',riskmode=budget,**cfg)
                a=out[0]
                rows.append(dict(tag=tag,label=label,budget=budget,risk=a.initial_risk.sum(),**metrics(out)))
        del e;gc.collect()
        write(rows,'next')
    t=pd.DataFrame(rows)
    for b in ['equal','stage','context','legacy']:
        p=t[t.budget==b]
        print(p.pivot(index='label',columns='tag',values=['net','n','stale']).round().to_string())
    protected()
