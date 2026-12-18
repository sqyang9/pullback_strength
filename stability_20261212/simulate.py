"""Research-only, R per opportunity. No portfolio or orders."""
from signals import D,S,load,dates,np,pd
import sys
def inside(price,p,t0):
    # Reject numerical dust at the open upper bound and include exactly 3%.
    return price>0 and .03-1e-12<=(price-p)/price<.05-1e-12 and price<t0-1e-12

def simulate(x,b,end,p,mode='base',defer=True):
    # end inclusive. Entry event is determined before viewing that session's high/low.
    d,o,h,l,c,v,raw=x
    a=o[b]
    r=a-p
    assert .03-1e-12<=r/a<.05-1e-12
    stop=p
    peak=a
    left=1.
    done=0.
    pending=''
    delay=0
    for k in range(b,end+1):
        why=''
        if pending:
            px=o[k]
            why=pending
        elif l[k]<stop:
            if k==b:
                pending='entry_break'
                continue
            px=min(stop,o[k])
            why='stop' if stop<=p else 'trail'
        elif k==end:
            px=c[k]
            why='time'
        elif mode=='stall' and k==b+4 and max(peak,c[k])<a+r:
            pending='stall'
        elif mode=='ma10' and k>=b+1 and c[k]<c[k-9:k+1].mean():
            pending='ma10'
        elif mode in ('half','combo') and left==1 and k>b and h[k]>=a+2*r:
            # Stop is evaluated first when both could occur intraday.
            done=1.
            left=.5
        if why:
            if defer and (v[k]<=0 or (h[k]<=l[k] and c[k]<c[k-1])):
                pending='locked'
                delay+=1
                continue
            return dict(gross=done+left*(px-a)/r, fee=a/r, hold=k-b+1,
                        sell=k,reason=why,delay=delay,open_price=a,stop0=p,width=r/a)
        peak=max(peak,c[k])
        stop=max(p,peak*(.92 if mode in ('tight','combo') else .85))
        if mode=='protect' and peak>=a+2*r: stop=max(stop,a)
    # Delayed sale at the horizon. Keep unresolved cases visible in exceptions.
    for k in range(end+1,len(c)):
        delay+=1
        if v[k]>0 and (h[k]>l[k] or c[k]>=c[k-1]):
            return dict(gross=done+left*(o[k]-a)/r,fee=a/r,hold=k-b+1,sell=k,
                        reason='locked',delay=delay,open_price=a,stop0=p,width=r/a)
    raise ValueError('unsold at right edge')

def simulate_event(x,e):
    d,o,h,l,c,v,raw=x
    i,j,p=e.i,e.j,e.pivot
    end=j+60
    b=j+1
    if end>=len(c): return
    if inside(o[b],p,c[i]):
        for variant in ('base','tight','protect','stall','ma10','half'):
            t=simulate(x,b,end,p,variant)
            yield variant,b,t
            if variant!='base': continue
            retry=dict(t)
            retry.update(gross=t['gross']/2,fee=t['fee']/2,second=False)
            if t['reason'] in ('stop','entry_break','locked') and t['gross']<0:
                for k in range(t['sell'],min(t['sell']+10,end-2)+1):
                    if inside(c[k],p,c[i]) and c[k]>c[k-1]:
                        if inside(o[k+1],p,c[i]):
                            y=simulate(x,k+1,end,p)
                            retry.update(gross=(t['gross']+y['gross'])/2,fee=(t['fee']+y['fee'])/2,
                                         second=True,sell=y['sell'],hold=y['sell']-b+1,
                                         next_width=y['width'],second_gross=y['gross'],second_fee=y['fee'],
                                         retry_bar=k+1,delay=t['delay']+y['delay'])
                        break
            yield 'retry',b,retry
    # First higher close within three sessions while still above pivot. Only one attempt.
    for k in range(j+1,j+4):
        if l[k]<p: break
        if c[k]>c[k-1] and inside(c[k],p,c[i]):
            if inside(o[k+1],p,c[i]):
                yield 'turn',k+1,simulate(x,k+1,end,p)
            break

def run(tag):
    events=pd.read_parquet(D/(tag+'_events.parquet'))
    out=[]
    valid=0
    for sym,g in events.groupby('sym'):
        x=load(tag,sym)
        ds=dates(x[0])
        for e in g.itertuples():
            if e.j+60>=len(ds): continue
            valid+=1
            for name,b,t in simulate_event(x,e):
                t=t.copy()
                u=t.pop('sell')
                t.update(sym=sym,d0=e.d0,d1=e.d1,variant=name,buy=ds[b],sell=ds[u],
                         ret60=e.ret60,m20=e.m20,m60=e.m60,improve=e.improve,median60=e.med60,
                         sector=e.is_strong,trend=e.trend,rising=e.rising,up=e.up,
                         gap=int(x[0,b]-x[0,e.j]),sector_name=e.sector_name,
                         horizon=ds[e.j+60],day1_break=x[3,b]<e.pivot)
                t['net']=t['gross']-.002*t['fee']
                t['stress']=t['gross']-.004*t['fee']
                out.append(t)
    df=pd.DataFrame(out).sort_values(['buy','sym','d0'])
    base=df.query("variant=='base'")
    if tag=='archive':
        prev=pd.read_csv(S/'open_test.csv',dtype={'sym':str})
        test=base.merge(prev,on=['sym','d0','d1'],suffixes=('','_old'),validate='1:1')
        print('prior comparison',len(test),len(base),'delayed',base.delay.gt(0).sum())
        missing=prev.merge(base,on=['sym','d0','d1'],how='outer',indicator=True)
        delta=missing[missing._merge!='both'].copy()
        assert len(delta)<25
        for z in delta.itertuples():
            e=events[(events.sym==z.sym)&(events.d0==z.d0)&(events.d1==z.d1)].iloc[0]
            a=load(tag,z.sym)[1,e.j+1]
            assert min(abs(1-e['pivot']/a-w) for w in [.03,.05])<1e-11 or abs(a-e.close_t0)<1e-11
        delta[['sym','d0','d1','_merge']].to_csv(D/'boundary.csv',index=False)
        assert np.allclose(test.query('delay==0').net,test.query('delay==0').net_old)
    assert df.width.between(.03-1e-12,.05-1e-12,inclusive='left').all()
    assert (df.buy>df.d1).all() and (df.sell>df.buy).all()
    df.to_parquet(D/(tag+'_trades.parquet'),index=False)
    print(tag,'confirmed',len(events),'mature',valid,'entered',len(base),'same stock on same day',base.duplicated(['sym','buy']).sum())
if __name__=='__main__':
    for t in sys.argv[1:] or ['archive','factor']: run(t)
