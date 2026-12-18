"""Per-signal simulated fills and marked, cumulative net R per unit initial risk."""
from feed import *
import pickle
EXITS=['H','protect','timeout']
TIMES=['now','late','slip','limit','split']
def quote(q,h,when):
    m=q.t+1+(when=='late')
    before=h[4*q.b:4*q.b+m,2]
    if not np.isfinite(before).all() or min(before)<q.pivot:return None
    o,hi,lo,cl=h[4*q.b+m,:4]
    if not np.isfinite(o):return None
    slip=.002 if when=='slip' else .001
    if when=='limit':
        # Accept the better open, otherwise require strict trade-through of the posted price.
        # Slippage is charged on top as execution cost. No high of the entry bar used to take profit.
        if o>q.confirm:
            if not lo<q.confirm:return None
            o=q.confirm
    e=o*(1+slip)
    if not inside(o,q.pivot,q.ceiling) or not inside(e,q.pivot,q.ceiling):return None
    return m,e,slip
def path(x,h,q,entry,mode):
    d,o,hi,l,c,v,rc=x
    b=q.b;p=q.pivot
    m,e,slip=entry
    risk=e-p;target=e+risk
    stop=p;peak=e;part=0.;left=1.;pending='';vals=[]
    sold1=-1;trimmed=False
    for k in range(b,len(c)):
        why=''
        if pending:
            if v[k]<=0 or (hi[k]<=l[k] and c[k]<c[k-1]):pending='locked'
            else:why=pending;px=o[k]
        else:
            for col in range(m if k==b else 0,4):
                op,top,lo,close=h[k*4+col,:4]
                missing=not np.isfinite(op+top+lo+close)
                if missing:op,top,lo,close=o[k],hi[k],l[k],c[k]
                if lo<stop:
                    if k==b:pending='entry_break'
                    elif v[k]<=0 or (hi[k]<=l[k] and c[k]<c[k-1]):pending='locked'
                    else:why='stop' if stop<=p else 'trail';px=min(stop,op)
                    break
                if k>=b+60 and (col==3 or missing):
                    if v[k]<=0 or (hi[k]<=l[k] and c[k]<c[k-1]):pending='locked'
                    else:why='time';px=c[k]
                    break
                if left==1. and k>b and top>=target and (not missing or col==0):
                    part=target*2/3;left=1/3;sold1=k
                if mode in ('trim','trim2','trim6') and left<1 and not trimmed and not missing:
                    second=e+{'trim':4,'trim2':2,'trim6':6}[mode]*risk
                    if top>=second:
                        part+=second*.25;left=1/12;trimmed=True
                if missing:break
        gross=part+left*(px if why else c[k])
        vals.append(((1-slip)*gross-1.002*e)/risk)
        if why:break
        if mode=='timeout' and k==b+4 and left==1. and not pending:pending='stall'
        peak=max(peak,c[k])
        if mode in ('protect','timeout') and left<1:stop=max(p,e,.92*peak)
        else:stop=max(p,.85*peak)
    if not why:why='open'
    return dict(sell=date(d[k]) if why!='open' else '9999-12-31',why=why,series=np.asarray(vals),price=e,
                width=risk/e,part=date(d[sold1]) if sold1>=0 else '',net=vals[-1],risk=1.,fee=e/risk)
def blend(a,b):
    if a is None and b is None:return None
    if a is None or b is None:return dict(a or b,risk=.5)
    n=max(len(a['series']),len(b['series']))
    series=sum(np.pad(t['series'],(0,n-len(t['series'])),mode='edge') for t in (a,b))/2
    return dict(sell=max(a['sell'],b['sell']),why='open' if 'open' in (a['why'],b['why']) else 'two',series=series,price=np.nan,
                width=np.nan,part='',net=series[-1],risk=1.,fee=(a['fee']+b['fee'])/2)
def build():
    f=pd.read_parquet(D/'feed.parquet')
    res={};ds={};summary=[]
    for (tag,sym),g in f.groupby(['source','sym']):
        x,h,ok,match=load5(tag,sym)
        for q in g.itertuples():
            ds[q.Index]=[date(j) for j in x[0,q.b:q.b+90]]
            for time in TIMES[:-1]:
                entry=quote(q,h,time)
                for mode in EXITS:
                    t=path(x,h,q,entry,mode) if entry else None
                    if t:
                        assert t['sell']>q.buy and len(t['series'])<=len(ds[q.Index])
                        assert q.buy>q.deadline or t['why']!='open'
                    res[q.Index,time,mode]=t
            for mode in EXITS:
                res[q.Index,'split',mode]=blend(res[q.Index,'now',mode],res[q.Index,'late',mode])
            if q.first:
                if q.t==0 and q.buy<=q.deadline:
                    for stem,time in [('', 'now'),('late_','late'),('slip_','slip')]:
                        t=res[q.Index,time,'H']
                        summary.append((tag,sym,q.buy,q.d0,stem,t['net'] if t else 0.,t['sell'] if t else ''))
    old=pd.read_csv(R/'phase4/plans.csv',dtype={'sym':str}).fillna('').set_index(['source','sym','buy','d0'])
    for tag,sym,buy,d0,stem,net,end in summary:
        r=old.loc[(tag,sym,buy,d0)]
        assert abs(r[stem+'net_H']-net)<1e-7 and end==r[stem+'sell_H'],(sym,buy,stem)
    assert len(summary)==3*len(old)
    print('prior path checks',len(summary),'all paths',len(res))
    with open(D/'paths.pkl','wb') as fp:pickle.dump((res,ds),fp,protocol=5)
if __name__=='__main__':build()
