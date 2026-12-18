from rev import *
def leaders():
    return {f'{rank}_{s}_{t}':dict(reversal()['reversal_red_5'],rank=rank,swing=s,take=t)
        for rank in ['mix','lead','wash','tight','quiet'] for s in (3,4,5) for t in (.75,1.)}
if __name__=='__main__':
    t=batch(Engine('archive','dip'),leaders(),'leader',times=['now'],details=False)
    print(t['label n median win months net ex3 ex25 dd stale 2026'.split()].sort_values('net',ascending=False).head(15).round(2).to_string(index=False))
