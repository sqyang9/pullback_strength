from evaluate6 import *
extras={f'{mode}_{cap}_{limit}_{breadth}':config(mode,'soft',cap,source='swing',limitextra=limit,wide=breadth)
         for mode in ('swing3','swing5') for cap in (4,5) for limit in (1,2) for breadth in (.4,.5)}
if __name__=='__main__':
    e=Test()
    t=batch(e,extras,label='swing',details=False)
    v=t.query("when=='now'").set_index('label')
    for w in ['late','slip']:v[w]=t[t.when==w].set_index('label').net
    print(v['n median win months net ex3 ex25 dd stale late slip extra extra_pnl'.split()].round(2).to_string())
