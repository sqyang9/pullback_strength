from last import *
def variants():
    return {f'{t}_{s}_{days}_{at}':dict(top,trail=t,satellite=s,swing=days,basis=.10,take=at)
      for t in ['runner','slow'] for s in [3,'bounce','vacant'] for days in (2,3) for at in [.75,1.]}
if __name__=='__main__':
    e=Engine('archive','dip');t=batch(e,variants(),'hybrid',times=['now'],details=False)
    print(t['label n median closed_win months net ex3 ex25 supp_net stale'.split()].sort_values('stale').round(3).to_string(index=False))
