from pathlib import Path
import sys,pickle
D=Path(__file__).resolve().parent
R=D.parent
sys.path.insert(0,str(R/'phase6'))
import market6
market6.D=D
from market6 import readhour,protected,load,aligned,Counter,ThreadPoolExecutor,date,nday,pd,np,write
from simulate import inside
def collect(sym,tag,x,raw):
    d,o,h,l,c,v,rc=x
    if len(c)<80:return
    lo=nday('2023-01-01' if tag=='archive' else '2024-01-01')
    end=nday('2026-12-11')
    a,ok,dry,match=aligned(x,raw,Counter())
    prev=np.roll(c,1)
    bad=np.cumsum((c/prev<.72)|(c/prev>1.38))
    def roll(arr,k):return pd.Series(arr).rolling(k).mean().to_numpy()
    m10=roll(c,10);ma=roll(c,20);above=roll(c>ma,10)
    eff=(c-np.roll(c,20))/np.maximum(1e-9,20*roll(abs(c-prev),20))
    score=(above>=.8).astype(int)+(ma>np.roll(ma,5))+((m10>ma)&(m10>np.roll(m10,3)))+(eff>=.25)
    rows=[]
    for period in (60,20,120):
        ph=pd.Series(h).rolling(period).max().shift().to_numpy()
        ids=np.flatnonzero((c>ph/.97)&(prev<=np.roll(ph,1))&(np.arange(len(c))>=max(period+1,62))&(d>=lo)&(d<end))
        for i in ids:
            if bad[i]!=bad[i-61]:continue
            p=ph[i];first=None;prior=-1
            for z in range(4*(i+1),min(len(a),4*(i+26))):
                b,t=divmod(z,4)
                if d[b]>end or not ok[z] or not ok[z-1] or a[z,2]<p:break
                s=a[z,3]
                if s>a[z-1,1] and s>a[z-1,3] and inside(s,p,c[i]):
                    if first is None:first=z
                    if t<2 and prior!=b:
                        prior=b
                        k=b-1
                        age=b-i
                        vr=v[i+1:b].mean()/max(v[i],1) if age>1 else np.nan
                        width=(h[i+1:b]-l[i+1:b]).mean()/max(h[i]-l[i],1e-8) if age>1 else np.nan
                        rows.append((sym,date(d[b]),date(d[i]),p,c[i],s/c[k]-1,period,t,int(z==first),age,score[k],eff[k],above[k],vr,width,int(dry[z-1]),s,c[i]/p-1))
                if t==3 and (not match[b] or l[b]<p):break
    if not rows:return
    k=max(0,np.searchsorted(d,lo)-65)
    return rows,(x[:,k:].copy(),a.reshape(-1,4,5)[k:,:,:4].copy(),ma[k:].copy(),m10[k:])
def make():
    protected()
    hashes=pd.read_csv(R/'phase4/hour_hash.csv',dtype={'sym':str}).set_index('sym').sha256.to_dict()
    files={tag:set(p.stem for p in (R/tag).glob('*.npy')) for tag in ['archive','factor']}
    syms=sorted(set.union(*files.values()))
    out={t:[] for t in files}
    def task(sym):
        raw=readhour(sym,nday('2026-12-11'))
        if raw is None:return {}
        assert raw[-1]==hashes[sym],sym
        return {t:collect(sym,t,load(t,sym),raw) for t in files if sym in files[t]}
    with open(D/'archive.cache','wb') as f,open(D/'factor.cache','wb') as g,ThreadPoolExecutor(5) as pool:
        for n in range(0,len(syms),100):
            group=syms[n:n+100]
            for sym,ans in zip(group,pool.map(task,group)):
                for t,res in ans.items():
                    if res:
                        rows,vals=res
                        out[t].extend(rows)
                        pickle.dump((sym,vals),f if t=='archive' else g,protocol=5)
            if n%1000==0:print(n,len(syms),[len(v) for v in out.values()],flush=True)
    market=pd.read_csv(R/'phase4/market.csv')
    for t,records in out.items():
        df=pd.DataFrame(records,columns='sym buy d0 pivot ceiling hour_ret period bar initial age score efficiency above volratio contraction dry signal jump'.split())
        df['kind']='base'
        df['morning']=df.buy.map(market[market.source==t].set_index('buy').morning)
        assert df.morning.notna().all()
        df=df.sort_values(['buy','bar','sym','d0']).reset_index(drop=True)
        df.to_csv(D/(t+'_plans.csv'),index=False,encoding='utf-8-sig')
        ref=pd.read_csv(R/('phase7/'+t+'_plans.csv'),dtype={'sym':str}).query("kind=='base'")
        new=df.query('period==60 and bar==0 and initial==1').drop_duplicates(['buy','sym'])
        print(t,len(new),len(ref),len(df),flush=True)
        assert len(new.merge(ref,on=['sym','buy','d0']))==len(ref)==len(new)
    protected()
if __name__=='__main__':make()
