"""Offline research only. Decisions determined strictly on completed bars."""
from inputs import *
from collections import Counter,defaultdict
import pyarrow.parquet as pq
import time
SLOTS=np.array([630,690,840,900])
def nday(s):return int(np.datetime64(s,'D').astype(int))
END=nday('2026-07-31')
BEGIN=nday('2023-01-01')
def readhour(sym,through=END+10):
    path=hourpath(sym)
    if not path.exists():return None
    f=pq.read_table(path,columns=['datetime','open','high','low','close','volume'],use_threads=False)
    z=f['datetime'].to_numpy().astype('datetime64[m]').astype('int64')
    days=z//1440
    t=z%1440
    slots=np.searchsorted(SLOTS,t)
    ok=(slots<4)&(t==SLOTS[np.minimum(slots,3)])&(days>=nday('2022-09-01'))&(days<=through)
    m=np.column_stack([f[x].to_numpy() for x in ['open','high','low','close','volume']])
    return days[ok],slots[ok],m[ok],hashlib.sha256(path.read_bytes()).hexdigest()

def aligned(x,raw,stat):
    day,o,h,l,c,v,rc=x
    a=np.full((len(o),4,5),np.nan)
    if raw is not None:
        ds,slot,bars,_=raw
        ids=np.searchsorted(day,ds)
        ok=(ids<len(o))&(day[np.minimum(ids,len(o)-1)]==ds)
        ix=ids[ok]*4+slot[ok]
        a.reshape(-1,5)[ix]=bars[ok]
        repeated=np.flatnonzero(np.bincount(ix,minlength=len(o)*4)>1)
        a.reshape(-1,5)[repeated]=np.nan
        stat['dupes']+=len(repeated)
    scale=c/rc
    a[:,:,:4]*=scale[:,None,None]
    active=(day>=BEGIN)&(day<=END)
    # Check only the open or a completed bar at the moment it becomes observable.
    opened=np.abs(a[:,0,0]-o)<=.001*o
    complete=np.isfinite(a[:,:,:4]).all(axis=(1,2))
    matched=complete&opened&(np.abs(a[:,:,1].max(1)-h)<=.001*h)&(np.abs(a[:,:,2].min(1)-l)<=.001*l)&(np.abs(a[:,3,3]-c)<=.001*c)
    stat['sessions']+=int(sum(active))
    stat['complete']+=int((active&complete).sum())
    stat['match']+=int((active&matched).sum())
    # At any time only validate the first open and preceding completed hours, never later bars.
    a[~opened]=np.nan
    flat=a.reshape(-1,5)
    good=np.isfinite(flat[:,:4]).all(1)&(flat[:,2]>0)&(flat[:,1]>=flat[:,2])
    # Compare a bar with the previous five bars at the same clock time to avoid volume seasonality.
    size=(flat[:,1]-flat[:,2]).reshape(-1,4)
    vol=flat[:,4].reshape(-1,4)
    def lag5(y):
        return np.vstack([np.full((5,4),np.nan),np.lib.stride_tricks.sliding_window_view(y[:-1],5,axis=0).mean(2)])
    dry=((size<=.75*lag5(size))&(vol<=.75*lag5(vol))&(vol>0)).reshape(-1)
    return flat,good,dry,matched

def sell(x,b,end,p,e,style,buy_low):
    day,o,h,l,c,v,raw=x
    r=e-p
    peak=e
    stop=p
    back=.92 if style=='combo' else .85
    left=1.
    proceeds=0.
    portion=-1
    pending=''
    for k in range(b,len(c)):
        why=''
        if pending:
            px=o[k];why=pending
        elif (buy_low if k==b else l[k])<stop:
            if k==b:pending='entry_break';continue
            px=min(stop,o[k]);why='trail' if stop>p else 'stop'
        elif k>=end:
            px=c[k];why='time'
        elif k>b and left==1 and style!='base':
            target=e+(2 if style=='combo' else 1)*r
            if h[k]>=target:
                if style=='cash':
                    px=target;why='target'
                else:
                    left=.5;proceeds=.5*target;portion=k
        if why:
            if v[k]<=0 or (h[k]<=l[k] and c[k]<c[k-1]):
                pending='locked';continue
            gross=proceeds+left*px
            return k,(gross*.999-e*1.002)/r,why,portion,gross*.999
        peak=max(peak,c[k])
        stop=max(p,peak*back)
    raise RuntimeError('insufficient exit history')

def entries(tag,sym,x,events,cal,raw,stat,watch=None):
    day,o,h,l,c,v,rc=x
    bars,good,dry,matched=aligned(x,raw,stat)
    bo,bh,bl,bc,bv=bars.T
    counter=Counter()
    out=[]
    def plan(rule,i,j,p,dec,origin):
        if day[dec//4]>END:return
        if watch is not None and rule=='F' and dec%4==0:
            watch.append((sym,int(day[dec//4]),int(day[i]),1-p/bc[dec]))
        nx=dec+1
        b=nx//4
        m=nx%4
        if b>=len(c) or day[b]>END:return
        if m==0 and cal.get(day[b-1])!=day[b]:
            counter['skip_gap']+=1;return
        if j+60>=len(c):
            counter['censored']+=1;return
        price=o[b] if m==0 else bo[nx]
        if not np.isfinite(price):
            counter['missing_open']+=1;return
        if not inside(price,p,c[i]) or not inside(price*1.001,p,c[i]):
            counter[rule+'_outside']+=1;return
        e=price*1.001
        # If a minute entry, no breach in the earlier completed bars is possible by construction.
        # For missing post-entry bars conservatively use the daily low, flag for sensitivity.
        low=l[b]
        if m and np.isfinite(bl[nx:b*4+4]).all():
            low=min(bl[nx:b*4+4])
            if l[b]<p and bl[b*4:nx].min()>=p:low=min(low,l[b])
        clean=bool(matched[origin:b+1].all())
        out.append((rule,i,j,p,dec,b,m,e,low,clean))
    def hour_trigger(i,j,p,stop,rules):
        start=4*(j+1)
        high=c[i]
        todo=set(rules)
        last=min(4*(stop+1),len(bc))
        for z in range(start,last):
            if not good[z] or not good[z-1]:
                counter['missing_path']+=1;break
            if bl[z]<p:break
            if bc[z]>bc[z-1] and inside(bc[z],p,high):
                for rule in sorted(todo):
                    if rule=='E' and not dry[max(start,z-4):z].any():continue
                    if rule=='F' and bc[z]<=bh[z-1]:continue
                    base=j if rule=='B' else z//4
                    plan(rule,i,base,p,z,j)
                    todo.remove(rule)
                if not todo:break
            if z%4==3 and (not matched[z//4] or l[z//4]<p):break
    for ev in events:
        i,j,p=ev.i,ev.j,ev.pivot
        plan('A',i,j,p,4*j+3,j)
        for k in range(j+1,j+6):
            if l[k]<p:break
            if c[k]>c[k-1] and inside(c[k],p,c[i]):
                plan('W',i,j,p,4*k+3,j)
                break
        hour_trigger(i,j,p,j+5,['B'])
    ph=np.roll(pd.Series(h).rolling(60).max().to_numpy(),1)
    pc=np.roll(c,1)
    bad=np.cumsum((c/pc<.72)|(c/pc>1.38))
    ids=np.flatnonzero((c>ph)&(pc<=np.roll(ph,1))&(np.arange(len(c))>=62)&(day>=BEGIN)&(day<END)&(c>ph/.97))
    for i in ids:
        if bad[i]!=bad[i-61]:continue
        p=ph[i]
        for k in range(i+1,min(i+26,len(c))):
            if l[k]<p or bad[k]!=bad[i]:break
            if c[k]>c[k-1] and inside(c[k],p,c[i]):
                plan('D',i,k,p,4*k+3,i)
                break
        hour_trigger(i,i,p,min(i+25,len(c)-1),['C','E','F'])
    stat.update(counter)
    rows=[]
    held={}
    # Earliest qualified buy for each symbol/day. This cap is applied separately later.
    for rule,i,j,p,dec,b,m,e,low,clean in sorted(out,key=lambda q:(q[5],q[6],q[1],q[2])):
        for style in ['base','combo','half','cash']:
            if held.get((rule,style),-1)>=b:continue
            k,net,why,part,proceeds=sell(x,b,j+60,p,e,style,low)
            held[rule,style]=k
            rows.append((sym,rule,style,int(day[i]),int(day[j]),int(day[dec//4]),dec%4,int(day[b]),m,int(day[k]),e,p,c[i],1-p/e,
                         net,net-.002/(1-p/e),why,part>=0,clean,low<p,k-b+1,proceeds,e*rc[b]/c[b]))
    return rows

def run():
    tags=['archive','factor']
    universe={}
    for tag in tags:
        syms={p.stem for p in (ROOT/tag).glob('*.npy')}
        d=pd.read_parquet(ROOT/(tag+'_events.parquet'))
        d=d[d.d1.between('2023-01-01','2026-07-31')]
        groups=defaultdict(list)
        for event in d.itertuples():groups[event.sym].append(event)
        dt=pd.to_datetime(pd.read_csv(ROOT/(tag+'_market.csv')).date).to_numpy().astype('datetime64[D]').astype(int)
        universe[tag]=syms,groups,dict(zip(dt,dt[1:]))
    names=sorted(set.union(*(u[0] for u in universe.values())))
    print(len(names),flush=True)
    results={t:[] for t in tags};stats={t:Counter() for t in tags}
    hashes=[]
    start=time.monotonic()
    with ThreadPoolExecutor(4) as pool:
        for a in range(0,len(names),100):
            batch=names[a:a+100]
            for sym,raw in zip(batch,pool.map(readhour,batch)):
                if raw is not None:hashes.append((sym,raw[3]))
                for tag in tags:
                    syms,ev,cal=universe[tag]
                    if sym not in syms:continue
                    x=load(tag,sym)
                    results[tag].extend(entries(tag,sym,x,ev.get(sym,[]),cal,raw,stats[tag]))
            if a%500==0:print(a,round(time.monotonic()-start,2),len(results['archive']),flush=True)
    pd.DataFrame(hashes,columns=['sym','sha256']).to_csv(D/'hour_hash.csv',index=False)
    (D/'audit.json').write_text(json.dumps(stats,indent=2,default=int))
    for tag,rows in results.items():
        print(tag,stats[tag],flush=True)
        f=pd.DataFrame(rows,columns='sym rule style d0 d1 decision slot buy t sell price pivot ceiling width net stress reason partial clean entry_break hold proceeds raw_buy'.split())
        for s in ['d0','d1','decision','buy','sell']:f[s]=pd.to_datetime(f[s],unit='D').dt.strftime('%Y-%m-%d')
        assert (f.sell>f.buy).all() and (f.price<f.ceiling).all()
        assert ((f.decision<f.buy)|((f.decision==f.buy)&(f.slot<f.t))).all()
        assert f.width.round(12).between(.03,.05,inclusive='left').all()
        f.to_parquet(D/(tag+'.parquet'),index=False)
        print(f.groupby(['rule','style']).net.agg(['size','mean']).round(3).to_string(),flush=True)
if __name__=='__main__':run()
