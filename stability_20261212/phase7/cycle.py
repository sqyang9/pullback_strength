from test7 import *
def cycle():
    return {f'{pool}_{rank}_{style}_{base}':dict(pool=pool,rank=rank,satellite=3,style=style,switch='off',trail='tight',katr=2,swing=2,extra_weight=.125,filt=base)
         for pool in ('both','break20','all') for rank in ('mix','quiet') for style in ('red','steady','calm') for base in ('all','cycle')}
if __name__=='__main__':
    e=Engine('archive',True)
    t=batch(e,cycle(),'cycle',times=['now'],details=False)
    print(t['label n median win months net ex3 ex25 dd stale'.split()].sort_values(['median','net'],ascending=False).head(16).round(2).to_string(index=False))
