from engine7 import *
from market6 import readhour,aligned,load,Counter,ThreadPoolExecutor,hashlib,pickle,protected
def build(reversal=False):
    protected()
    hashes=pd.read_csv(D.parent/'phase4/hour_hash.csv',dtype={'sym':str}).set_index('sym').sha256.to_dict()
    for tag in ['archive','factor']:
        prior=pd.read_csv(D/(tag+'_plans.csv'),dtype={'sym':str})
        done=set(prior.sym)
        if reversal:done.update(pd.read_csv(D/(tag+'_break20.csv'),dtype={'sym':str}).sym)
        market=pd.read_csv(D.parent/'phase4/market.csv').query('source==@tag').set_index('buy').morning
        begin=nday(START if tag=='archive' else '2024-01-01')
        def one(sym):
            x=load(tag,sym);d,o,h,l,c,v,raw=x
            if len(d)<90:return
            ma=pd.Series(c).rolling(20).mean().to_numpy()
            # Resistance in the twenty days before the five most recent sessions.
            P=pd.Series(h).rolling(20).max().shift(5).to_numpy()
            fresh=pd.Series(c).rolling(5).max().to_numpy()
            z=np.flatnonzero((d>=begin)&(d<nday('2026-12-11'))&(ma>np.roll(ma,5))&(c>P)&(c<1.06*P)&(c<fresh)&(c>ma))+1
            if reversal:
                slow=pd.Series(c).rolling(60).mean().to_numpy()
                peak=pd.Series(h).rolling(6).max().to_numpy()
                P=pd.Series(l).rolling(3).min().to_numpy()
                z=np.flatnonzero((d>=begin)&(d<nday('2026-12-11'))&(slow>np.roll(slow,10))&(ma>slow)&(c<.94*peak)&(c<np.roll(c,1)))+1
            if not len(z):return
            f=readhour(sym,nday('2026-12-11'))
            if f is None:return
            assert f[-1]==hashes[sym]
            a,ok,_,_=aligned(x,f,Counter())
            res=[]
            for j in z:
                if j>=len(c) or j<80 or not ok[4*j] or not ok[4*j-1]:continue
                p=P[j-1];s=a[4*j,3]
                if reversal:
                    p=min(p,a[4*j,2])
                    if s<=a[4*j,0] or s<=c[j-1] or not .03<=1-p/s<.05:continue
                elif a[4*j,2]<p or s<=a[4*j-1,1] or s<=c[j-1] or not .03<=1-p/s<.05:continue
                if (np.abs(c[j-60:j]/c[j-61:j-1]-1)>.28).any():continue
                res.append((sym,date(d[j]),date(d[j-1]),p,np.inf,s/c[j-1]-1,'dip' if reversal else 'break20',v[j-1]/v[j-21:j-1].mean()))
            if not res:return
            if sym in done:return sym,res,None
            k=max(0,np.searchsorted(d,begin)-65)
            return sym,res,(x[:,k:].copy(),a.reshape(-1,4,5)[k:,:,:4].copy(),ma[k:].copy(),pd.Series(c).rolling(10).mean().to_numpy()[k:])
        data=[]
        with open(D/(tag+('_dip.cache' if reversal else '_more.cache')),'wb') as fp,ThreadPoolExecutor(5) as pool:
            for r in pool.map(one,sorted(p.stem for p in (D.parent/tag).glob('*.npy'))):
                if not r:continue
                s,rows,vals=r;data.extend(rows)
                if vals is not None:pickle.dump((s,vals),fp,protocol=5)
        v=pd.DataFrame(data,columns='sym buy d0 pivot ceiling hour_ret kind vol'.split())
        v['morning']=v.buy.map(market)
        assert v.morning.notna().all()
        write(v,tag+('_dip' if reversal else '_break20'));print(tag,len(v),flush=True)
if __name__=='__main__':build()
