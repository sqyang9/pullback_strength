from decision7 import *
def keep():
    return {f'{label}_{tr}':dict(plans7[label],trail=tr) for tr in ['leader','persistent','stock'] for label in ('bounce','active','rotate','cap')}
if __name__=='__main__':
    t=batch(Engine('archive','dip'),keep(),'keep',times=['greenPM','green14'],details=False)
    print(t['label when n median closed_win months net ex3 stale supp_net'.split()].sort_values('stale').round(3).to_string(index=False))
