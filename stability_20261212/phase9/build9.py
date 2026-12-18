from pathlib import Path
import sys,pickle
D=Path(__file__).resolve().parent
R=D.parent
sys.path.insert(0,str(R/'phase6'))
import market6
market6.D=D
from market6 import readhour,load,aligned,Counter,ThreadPoolExecutor,date,nday,pd,np,write
def protected():
    import json,hashlib
    checks=json.loads((R/'frozen'/'sha256.json').read_text(encoding='utf8'))
    for name,a in checks.items():
        assert hashlib.sha256((R/'frozen'/Path(name).name).read_bytes()).hexdigest()==a
    b=Path(r'E:\00_programing\A股回踩压缩策略研究_20261107\backups\20261212-1118_窄止损稳定性研究基线')
    files=json.loads((b/'manifest.json').read_text(encoding='utf8'))['files']
    before=D/'original_before.json'
    now={};changed=[]
    for r in files:
        name=r['rel']
        assert hashlib.md5((b/'files'/name).read_bytes()).hexdigest()==r['md5'],name
        now[name]=hashlib.md5((R.parent/name).read_bytes()).hexdigest()
        if now[name]!=r['md5']:changed.append(name)
    if not before.exists():before.write_text(json.dumps(now,ensure_ascii=False,indent=2),encoding='utf8')
    assert now==json.loads(before.read_text(encoding='utf8'))
    print('original & backup',len(checks),len(files),'preexisting changes',changed,flush=True)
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
    slow=roll(c,60)
    stack=roll((ma>slow).astype(float),60)*60
    for period in (60,):
        ph=pd.Series(h).rolling(period).max().shift().to_numpy()
        ids=np.flatnonzero((c>ph/.97)&(prev<=np.roll(ph,1))&(np.arange(len(c))>=max(period+1,62))&(d>=lo)&(d<end))
        for i in ids:
            if bad[i]!=bad[i-61]:continue
            p=ph[i];first=None;prior=-1
            near=h[i-20:i].max();mid=h[i-60:i-20].max()
            far=h[i-120:i-60].max() if i>=120 else np.nan
            def aligned_level(u):return bool(abs(u/p-1)<=.015 and c[i]>u)
            levels=sum(map(aligned_level,[near,mid,far]))
            nested=i>=120 and aligned_level(near) and aligned_level(max(p,far))
            stackdays=int(round(stack[i])) if i>=118 else -1
            stage='unknown' if stackdays<0 else 'flat' if not (c[i]>ma[i]>ma[i-5]) else 'early' if stackdays<=20 else 'late' if stackdays>40 else 'middle'
            turns=0;outside=False;lasttouch=-1;breaks=None;reason='expired';kk=len(rows)
            for z in range(4*(i+1),min(len(a),4*(i+26))):
                b,t=divmod(z,4)
                if d[b]>end or not ok[z] or not ok[z-1] or a[z,2]<p:
                    reason='broken' if ok[z] and a[z,2]<p else 'invalid'
                    breaks=date(d[b]);break
                s=a[z,3]
                if first is not None and 1-p/s>=.05:outside=True
                if s>a[z-1,1] and s>a[z-1,3] and inside(s,p,c[i]):
                    if first is None:first=z;lasttouch=b
                    if outside and b-lasttouch>=2:turns+=1;outside=False;lasttouch=b
                    if t<2 and prior!=b:
                        prior=b
                        k=b-1
                        age=b-i
                        vr=v[i+1:b].mean()/max(v[i],1) if age>1 else np.nan
                        width=(h[i+1:b]-l[i+1:b]).mean()/max(h[i]-l[i],1e-8) if age>1 else np.nan
                        n=age-1;half=n//2
                        cut=i+1+half
                        seq=v[i+1:b];rng=(h[i+1:b]-l[i+1:b]);down=seq*(c[i+1:b]<prev[i+1:b])
                        def ratio(vec):
                            if n<4 or vec[:half].mean()<=0:return np.nan
                            return vec[half:].mean()/vec[:half].mean()
                        v2,r2,d2=map(ratio,[seq,rng,down])
                        pull=vr<1 and width<1
                        progressive=pull and v2<1 and r2<1
                        rows.append((sym,date(d[b]),date(d[i]),p,c[i],s/c[k]-1,period,t,int(z==first),age,score[k],eff[k],above[k],vr,width,int(dry[z-1]),s,c[i]/p-1,stage,stackdays,levels,int(nested),near,mid,far,v2,r2,d2,int(pull),int(progressive),date(d[first//4]),first%4,turns,int(b==lasttouch and turns>0),int(i>=120)))
                if t==3 and (not match[b] or l[b]<p):
                    breaks=date(d[b]);reason='invalid';break
            if not breaks:
                breaks=date(d[min(i+25,len(d)-1)])
                if i+25>=len(d):reason='censored'
            for r in range(kk,len(rows)):rows[r]+= (breaks,reason,)
    if not rows:return
    k=max(0,np.searchsorted(d,lo)-65)
    return rows,(x[:,k:].copy(),a.reshape(-1,4,5)[k:,:,:4].copy(),ma[k:].copy(),m10[k:])
def make():
    protected()
    hashes=pd.read_csv(R/'phase4/hour_hash.csv',dtype={'sym':str}).set_index('sym').sha256.to_dict()
    files={tag:set(p.stem for p in (R/tag).glob('*.npy')) for tag in ['archive','factor']}
    syms=sorted(set.union(*files.values()))
    out={t:[] for t in files}
    stamps=[]
    def task(sym):
        raw=readhour(sym,nday('2026-12-11'))
        if raw is None:return {}
        stamps.append((sym,hashes.get(sym),raw[-1],hashes.get(sym)==raw[-1]))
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
    write(pd.DataFrame(stamps,columns=['sym','prior','current','same']),'hour_sources')
    market=pd.read_csv(R/'phase4/market.csv')
    for t,records in out.items():
        df=pd.DataFrame(records,columns='sym buy d0 pivot ceiling hour_ret period bar initial age score efficiency above volratio contraction dry signal jump stage stackdays levels nested recent_high mid_high far_high vr2 ar2 down2 pull progressive firstday firstslot turns distinct complete watchend whyend'.split())
        df['kind']='base'
        df['morning']=df.buy.map(market[market.source==t].set_index('buy').morning)
        assert df.morning.notna().all()
        df=df.sort_values(['buy','bar','sym','d0']).reset_index(drop=True)
        df.to_csv(D/(t+'_plans.csv'),index=False,encoding='utf-8-sig')
        ref=pd.read_csv(R/('phase8/'+t+'_plans.csv'),dtype={'sym':str}).query("period==60")
        keys=['sym','buy','d0','bar','initial']
        both=ref.merge(df,on=keys,how='outer',indicator=True,validate='1:1')
        print(t,both._merge.value_counts(),flush=True)
        write(both[both._merge!='both'],t+'_differences')
    protected()
if __name__=='__main__':make()
