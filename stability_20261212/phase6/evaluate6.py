from account import *
def stats(a,b,l,z):
    nav=z.nav.values
    ix=np.flatnonzero(np.diff(np.maximum.accumulate(np.r_[CASH,nav]))>1e-7)
    idx=np.r_[-1,ix,len(nav)];k=np.diff(idx).argmax()
    mo=z.groupby(z.day.str[:7]).change.sum()
    freq=a.groupby(a.buy.str[:7]).size().reindex(mo.index,fill_value=0)
    seq=np.r_[-1,np.flatnonzero(z.day.isin(a.buy)),len(z)]
    annual=a.groupby(a.buy.str[:4]).pnl.sum()
    loss=streak=0
    for pnl in a[a.reason!='open'].sort_values(['sold','sym']).pnl:
        loss=loss+1 if pnl<0 else 0;streak=max(streak,loss)
    return dict(n=len(a),days=a.buy.nunique(),median=freq.median(),empty=(freq==0).sum(),dry=np.diff(seq).max()-1,
        win=(a.pnl>0).mean(),closed_win=(a[a.reason!='open'].pnl>0).mean(),streak=streak,months=sum(mo>1e-6),ratio=(mo>1e-6).mean(),net=a.pnl.sum(),
        ex3=a.pnl.sum()-a.pnl.nlargest(3).sum(),ex25=a[~a.buy.str.startswith('2025')].pnl.sum(),best=a.pnl.max(),
        dd=-z.dd.min(),stale=np.diff(idx).max()-1,peak=z.day.iloc[max(0,idx[k])],recover=z.day.iloc[idx[k+1]] if idx[k+1]<len(z) else 'open',
        avgheld=z.held.mean(),peakheld=z.held.max(),mincash=z.cash.min(),helddays=(z.held>0).sum(),stubdays=sum(z.stub>0),stubs=sum(a.stub!=''),stub_change=a.stub_change.sum(),
        first=sum(a['first']!=''),second=sum(a.second!=''),gap=a.gap.dropna().median() if a.gap.notna().any() else np.nan,sameday=sum(a.gap==0),small=sum(a.qty==100),
        open_n=sum(a.reason=='open'),extra=sum(a.kind=='extra'),extra_pnl=a[a.kind=='extra'].pnl.sum(),reject=sum(b.status=='weaker'),full_stronger=sum((b.status=='full')&b.stronger),badlot=sum(b.status=='lot'),**annual.to_dict())
def config(mode='weak',rank='compare',cap=4,**k):return dict(mode=mode,rank=rank,cap=cap,**k)
tests={'cash8':config('old','mix',8),'cash4':config('old','mix'),'wait':config('wait','mix'),'weak':config('weak','mix'),
       'compare':config(),'oldcomp':config('old'),'waitcomp':config('wait'),'short':config('short'),'hold':config('hold'),'waitlong':config('waitlong'),
       'fast':config(rank='fast'),'half':config(frac=.5),'three':config(cap=3),'five':config(cap=5),'eight':config(cap=8),
       'extra':config(source='extra'),'fill':config(source='fill'),'fillmix':config(source='fill',rank='mix'),'fillfast':config(source='fill',rank='fast')}
def batch(engine,names,start=START,end=END,times=('now','late','slip'),label='main',details=True):
    result=[];frames=[[],[],[],[]]
    for name,cfg in names.items():
        for time in times:
            out=engine.walk(start=start,end=end,when=time,**cfg)
            param=dict(label=name,tag=engine.tag,when=time)
            result.append(dict(**param,**stats(*out)))
            if details and time=='now':
                for dest,df in zip(frames,out):dest.append(df.assign(**param))
    if details:
        for f,stem in zip(frames,['trades','decisions','sales','equity']):write(pd.concat(f),label+'_'+stem)
    t=pd.DataFrame(result);write(t,label)
    return t
def show(t):
    a=t[t.when=='now'].set_index('label').copy()
    for tm in ['late','slip']:a[tm]=t[t.when==tm].set_index('label').net
    print(a['n median win months net ex3 ex25 dd stale first second gap stubs stub_change open_n late slip'.split()].round(2).to_string(),flush=True)
if __name__=='__main__':
    engine=Test()
    show(batch(engine,tests))
    print('done',flush=True)
