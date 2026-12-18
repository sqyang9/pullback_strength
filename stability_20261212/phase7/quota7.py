from confirm7 import *
def profile():
    return {f'{n}_{basis}':dict(top,satellite=n,basis=basis) for n in [2,3,'bounce','deep','cap','vacant'] for basis in [.08,.10,.12]}
if __name__=='__main__':
    data=[]
    for tag in ['archive','factor']:
        e=Engine(tag,'dip')
        if tag=='archive':
            t=batch(e,profile(),'allocation',times=['now'],details=False)
            print(t['label n median closed_win months stale net supp_net ex3 2026'.split()].round(3).to_string(index=False))
        for a in [True,False]:
            t=batch(e,dict(profile(),base=configs['base'],joint=top),tag+'_align'+str(a),times=['now'],start='2024-01-01',agree=a,details=False)
            data.append(t.assign(agree=a))
        e.price.cache_clear();del e;gc.collect()
    v=pd.concat(data);write(v,'alignment')
    print(v.pivot_table(index='label',columns=['tag','agree'],values=['net','ex25']).round().to_string())
