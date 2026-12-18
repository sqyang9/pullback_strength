from test7 import *
def design():
    return {f'{p}_{t}_{s}':dict(pool=p,trail=t,switch=s,katr=2 if t!='wide' else 3,shortage=3 if t=='pulse' else 0)
            for p in ['base','both','break20','volume','joint','all'] for t in ['wide','tight','turn','pulse'] for s in ('off','strict')}
if __name__=='__main__':
    e=Engine('archive',True);t=batch(e,design(),'frequency',times=['now'],details=False)
    print(t[t['when']=='now']['label n median win months net ex3 ex25 dd stale swaps second x100'.split()].round(2).to_string(index=False))
