from test7 import *
def sat():
    return {f'{pool}_{n}_{s}':dict(pool=pool,satellite=n,style=s,switch='off',extra_weight=.125,swing=2) for pool in ('break20','both','all') for n in (1,2,3) for s in ('calm','green','red','rebound','steady')}
if __name__=='__main__':
    e=Engine('archive',True)
    t=batch(e,sat(),'sat',times=['now'],details=False)
    print(t['label n median win months net ex3 ex25 dd stale'.split()].sort_values(['median','net'],ascending=False).head(14).round(2).to_string(index=False))
