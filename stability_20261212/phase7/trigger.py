from cycle import *
def setups():
    return {f'{sty}_{target}_{w}':dict(pool='both',rank='quiet',satellite=3,style=sty,switch='off',trail='tight',katr=2,swing=2,extra_weight=w,filt='cycle',take=target)
      for sty in ('steady','dip','rise','new','rally','red','quiet') for target in (.5,.75,1.) for w in (.125,.25)}
if __name__=='__main__':
    t=batch(Engine('archive'),setups(),'trigger',times=['now'],details=False)
    print(t[t['median']>=8]['label n median win months net ex3 ex25 dd stale extra_pnl 2026'.split()].sort_values(['win','net'],ascending=False).head(15).round(2).to_string(index=False))
