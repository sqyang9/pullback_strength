from engine8 import *
A=('first','noon')
B=A+('repeat',)
C=B+('p120','p20')
cases={
    'core':{},
    'noon':dict(groups=A),
    'repeat':dict(groups=B),
    'plus120':dict(groups=B+('p120',)),
    'plus20':dict(groups=B+('p20',)),
    'allgreen':dict(groups=C),
    'core_full':dict(env='all'),
    '60all':dict(env='all',groups=B),
    'all':dict(env='all',groups=C),
    'redTrend':dict(env='select',groups=C),
    'redTurn':dict(env='rising',groups=C),
    'dry':dict(env='all',groups=C,rule='tight'),
    'dryMore':dict(env='all',groups=C,rule='extend'),
    'strong':dict(env='all',groups=C,rule='strong'),
    'cool':dict(env='all',groups=C,rule='cool'),
    'freshMore':dict(env='all',groups=C,rule='fresh'),
    'trendRank':dict(env='all',groups=C,rank='trend'),
    'coreRank':dict(env='all',groups=C,rank='core'),
    'tightRank':dict(env='all',groups=C,rank='compress')}
def run():
    rows=[];cohorts=[];logs=[];full=[]
    for tag in ['archive','factor']:
        e=Engine(tag)
        start=START if tag=='archive' else '2024-01-01'
        for label,params in cases.items():
            for riskmode in (['legacy','equal','tier'] if label in ['core','allgreen','60all','all','core_full'] else ['equal','tier']):
                out=e.walk(start=start,riskmode=riskmode,**params)
                s=metrics(out);a=out[0]
                rows.append(dict(tag=tag,label=label,budget=riskmode,**s))
                if label in ['core','all','60all','allgreen'] and riskmode=='equal':
                    cohorts.append(a.assign(label=label,tag=tag))
                    logs.append(e.log.assign(label=label,tag=tag))
                if label=='core' and riskmode=='legacy':
                    print('replica',tag,s['n'],s['net'],flush=True)
                if tag=='archive':print(label,riskmode,s['n'],s['median'],round(s['net']),s['stale'],flush=True)
            write(rows,'grid')
        del e;gc.collect()
    write(pd.concat(cohorts),'samples');write(pd.concat(logs),'pipeline')
    protected()
if __name__=='__main__':run()
