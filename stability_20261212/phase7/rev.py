from test7 import *
def reversal():
    return {f'{p}_{s}_{t}':dict(pool=p,style=s,rank='quiet',filt='cycle',trail='tight',switch='off',katr=2,swing=t,satellite=3,extra_weight=.125)
        for p in ['reversal','onlydip'] for s in ['steady','green','red','calm','lowvol','highvol','rally'] for t in (2,5)}
if __name__=='__main__':
    e=Engine('archive','dip')
    t=batch(e,reversal(),'rev',times=['now'],details=False)
    print(t['label n median win months net ex3 ex25 dd stale 2026'.split()].sort_values('net',ascending=False).round(2).to_string(index=False))
