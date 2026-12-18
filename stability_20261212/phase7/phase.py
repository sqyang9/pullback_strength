from test7 import *
def regime():
    return {f'{rank}_{filt}_{opt}':dict(rank=rank,filt=filt,switch='off',riskbg=(opt=='reduce'),trail=('tight' if opt=='tight' else 'wide'),katr=2 if opt=='tight' else 3)
    for rank in ['mix','trend','early'] for filt in ['all','calm','bull','up','phase'] for opt in ['hold','reduce','tight']}
if __name__=='__main__':
    e=Engine('archive')
    t=batch(e,regime(),'regime',times=['now','late'],details=False)
    a=t[t.when=='now'].set_index('label')
    a['late']=t[t.when=='late'].set_index('label').net
    print(a['n median win months net ex3 ex25 dd stale late 2026'.split()].sort_values('stale').head(12).round(2).to_string())
