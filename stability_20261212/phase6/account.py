"""Research only. Each order uses only pre-entry facts and the prior close balance."""
from market6 import *
from functools import lru_cache
from bisect import bisect_left
END='2026-07-31';START='2023-01-01';CASH=300000.
def fee(v):return max(5,v*.001)
def minlot(sym):return 200 if sym.startswith(('688','689')) else 100
def sized(part,left,minimum,keep):
    amount=min(int(part/100+.5)*100,left-keep)
    return amount if amount>=minimum else 0
def strength(x,a,j):
    if j<20 or j>=len(a) or not np.isfinite(a[j,0,3]):return None
    c=a[j,0,3]
    return .5*(c/x[4,j-5]+c/x[4,j-20])-1
def sig(q):return q.sym,q.buy,q.d0,q.kind
def plans(tag):
    return pd.read_csv(D/(tag+'_plans.csv'),dtype={'sym':str})
class Test:
    def __init__(self,tag='archive'):
        self.tag=tag;self.data={}
        with open(D/(tag+'.cache'),'rb') as f:
            while True:
                try:s,x=pickle.load(f)
                except EOFError:break
                self.data[s]=x
        self.cal=pd.read_csv(R/(tag+'_market.csv')).date.to_numpy()
        self.idays={d:i for i,d in enumerate(self.cal)}
        self.ds=np.array(self.cal,dtype='datetime64[D]').astype(int)
        self.byday={};self.f=plans(tag)
        other=plans('archive' if tag=='factor' else 'factor')
        self.common={sig(q) for q in other.itertuples() if q.morning>=.4}
        self.market={}
        for q in self.f.itertuples():
            if q.morning<.4:continue
            x,a,_,_=self.data[q.sym];j=np.searchsorted(x[0],nday(q.buy))
            assert x[0,j]==nday(q.buy)
            self.market[q.Index]=(j,strength(x,a,j))
            self.byday.setdefault(q.buy,[]).append(q)
        self.byday=sorted(self.byday.items())
    @lru_cache(None)
    def simulate(self,q,qty,mode,when,delay,frac,retain):
        x,a,ma,avg=self.data[q.sym];d,o,h,l,c,v,raw=x
        j,_=self.market[q.Index];slip=.002 if when=='slip' else .001
        m=2 if when=='late' else 1
        scale=raw[j]/c[j]
        p=q.pivot;E=a[j,m,0]*(1+slip);risk=E-p
        prevpeak=E;stop=p;remaining=qty;mini=minlot(q.sym)
        target=E+risk;highbar=E+4*risk
        first=None;second=None;armed=False;pending=False;weak=False
        sales=[];values=[];shares=[];money=0.;missing=0;exitday=10**8
        drift=False
        short_setup=q.kind=='extra' and mode in ('swing3','swing5')
        def sell(n,price,reason,bar):
            nonlocal remaining,money,first,second,exitday
            assert n>0 and n%100==0 and (n>=mini or n==remaining) and n<=remaining and k>j
            cash=price*scale*(1-slip)*n
            received=cash-fee(cash)
            remaining-=n;money+=received
            sales.append((int(d[k]),bar,reason,n,price*scale*(1-slip),received,remaining))
            if reason=='first':first=k
            elif reason=='second':second=k
            if not remaining:exitday=int(d[k])
        for k in range(j,len(d)):
            locked=v[k]<=0 or (h[k]<=l[k] and c[k]<c[k-1])
            if pending and not locked:
                sell(remaining,o[k],'delayed_stop',0)
            elif not pending:
                for col in range(m if k==j else 0,4):
                    op,top,lo,cl=a[k,col]
                    miss=not np.isfinite(op+top+lo+cl)
                    if miss:op,top,lo,cl=o[k],h[k],l[k],c[k];missing+=1
                    if lo<stop:
                        if k==j or locked:pending=True
                        else:sell(remaining,min(op,stop),'trail' if stop>p else 'stop',col)
                        break
                    if k==j:
                        if miss:break
                        continue
                    if locked:break
                    if col==0 and drift:
                        sell(remaining,op,'fade',col)
                        break
                    # Decision at the open uses through yesterday's close only.
                    if col==0 and weak and remaining>100:
                        amount=sized(remaining-100,remaining,mini,100)
                        if amount and retain in ('none','first'):amount=remaining
                        if amount:sell(amount,op,'second',0)
                        weak=False
                        if not remaining:break
                    if first is None and top>=target and (not miss or col==0):
                        amount=sized(qty*frac,remaining,mini,100)
                        if amount and retain=='none' and remaining-amount==100:amount=remaining
                        if amount:sell(amount,target,'first',col)
                        if not remaining:break
                    if first is not None and not miss and top>=highbar:
                        armed=True
                        if second is None and (mode=='old' or (mode=='wait' and k-first>=delay)):
                            keep=max(100,int(qty/1200+.5)*100) if mode=='old' else 100
                            amount=sized(remaining-keep,remaining,mini,keep)
                            if amount:sell(amount,highbar,'second',col)
                    if k>=j+60 and (col==3 or miss):
                        extended=mode in ('trail','fade','recycle','swing3','swing5')
                        runner=(extended or mode in ('weak','hold','waitlong')) and remaining==100 and first is not None
                        if extended and first is not None and remaining>100:
                            if k-first>=delay and remaining-100>=mini:
                                sell(remaining-100,c[k],'second',3)
                            runner=True
                        if mode in ('hold','patient') and first is not None:runner=True
                        if not runner:sell(remaining,c[k],'time',3)
                        break
                    if miss:break
            prevpeak=max(prevpeak,c[k]);stop=max(p,.85*prevpeak)
            if mode in ('fade','recycle') and k-j>=4 and first is None and c[k]<E and c[k]<avg[k]:drift=True
            if mode=='recycle' and first is not None and k+1-first>=delay and not armed and c[k]<avg[k]:drift=True
            if short_setup and k-j>=int(mode[-1])-1 and first is None and c[k]<target:drift=True
            if short_setup and first is not None and not armed and k+1-first>=delay and c[k]<avg[k]:drift=True
            if mode in ('weak','short','waitlong','trail','fade','recycle','swing3','swing5','patient') and first is not None and armed and second is None:
                weak=(k+1-first>=delay and (c[k]<avg[k] or mode=='waitlong'))
            mark=c[k]*scale*remaining*(1-slip)
            values.append(money+(mark-fee(mark) if remaining else 0))
            shares.append(remaining)
            if not remaining:break
        days=d[j:j+len(values)].astype(int)
        return exitday,sales,np.array(values),days,shares,missing
    @lru_cache(None)
    def price(self,q,when):
        x,a,_,_=self.data[q.sym];j,_=self.market[q.Index];m=2 if when=='late' else 1
        if not np.isfinite(a[j,:m,2]).all() or min(a[j,:m,2])<q.pivot:return
        o=a[j,m,0];e=o*(1+(.002 if when=='slip' else .001))
        if not np.isfinite(o) or not inside(o,q.pivot,q.ceiling) or not inside(e,q.pivot,q.ceiling):return
        scale=x[6,j]/x[4,j]
        return e*scale,(e-q.pivot)*scale
    def walk(self,start=START,end=END,cap=4,mode='weak',rank='compare',source='base',when='now',delay=5,frac=2/3,unit=3000,agree=False,skip=(),limitextra=2,wide=.4,retain='all',active=None):
        cash=CASH;held={};orders=[];fills=[];legs=[];returned=Counter();changes=Counter()
        last='';ledger=[];stocks=Counter();tails=Counter();cashlog=Counter();snap=Counter()
        ns=self.idays[start] if start in self.idays else np.searchsorted(self.cal,start)
        ne=np.searchsorted(self.cal,end,side='right')
        days=self.ds[ns:ne];endday=days[-1]
        cursor=0
        for dt,batch in self.byday:
            if dt<start or dt>end or dt in skip:continue
            today=nday(dt)
            while cursor<len(days) and days[cursor]<today:
                cash+=returned[days[cursor]];cursor+=1
            held={s:z for s,z in held.items() if z[0]>=today}
            items=[q for q in batch if q.d0>=start and (not agree or sig(q) in self.common) and q.sym not in held]
            base=[q for q in items if q.kind=='base']
            extra=[q for q in items if q.kind=='extra' and q.morning>=wide]
            if source=='base':items=base
            elif source=='extra':items=extra
            elif source=='fill':items=base or extra
            elif source=='idle':items=base or (extra if len(held)<=1 else [])
            elif source=='swing':items=base or (extra if sum(z[2]=='extra' for z in held.values())<limitextra else [])
            else:raise ValueError(source)
            if not items:continue
            nheld=len(held);strong=len(items)>=2 and items[0].morning>.5
            weights=sum(z[1] for z in held.values())
            w=.5 if strong else .25
            slots=min(cap-nheld,2 if strong and nheld<=4 else 1)
            if active:
                tiny=sum(z[3]<today for z in held.values())
                slots=max(0,min(slots,active-(nheld-tiny)))
            if source=='idle' and not base:w=.25;slots=min(1,slots)
            if source=='swing' and not base:w=.25;slots=min(1,slots)
            if not strong and weights>=2:slots=0
            if weights+w*slots>4:slots=int((4-weights)/w)
            current={}
            for s in held:
                x,a,_,_=self.data[s];jj=np.searchsorted(x[0],today)
                if jj<len(a) and x[0,jj]==today:
                    sc=strength(x,a,jj)
                    if sc is not None:current[s]=sc
            low=min(current.values(),default=None)
            if rank=='fast':items.sort(key=lambda q:(-self.market[q.Index][1],key(q.sym)))
            else:items.sort(key=lambda q:(abs(q.hour_ret-.0125),key(q.sym)))
            taken=0
            for q in items:
                score=self.market[q.Index][1];out='';B=0
                beaten=low is not None and score>low
                budget=w
                if rank=='soft' and low is not None and not beaten:budget=.5*w
                if slots==0:out='full' if nheld>=cap else 'reserve'
                elif taken>=slots:out='rank'
                elif rank in ('compare','fast') and low is not None and not beaten:out='weaker'
                else:
                    taken+=1
                    price=self.price(q,when)
                    if not price:out='price'
                    else:
                        entry,risk=price
                        funds=min(CASH*.25,cash)
                        B=int(min(budget*unit/risk,funds/entry)/100)*100
                        while B>0 and B*entry+fee(B*entry)>funds:B-=100
                        if B<minlot(q.sym):out='lot'
                        else:out='buy'
                orders.append((dt,q.sym,q.kind,out,nheld,score,low,beaten,','.join(f'{s}={v:.5f}' for s,v in current.items())))
                if out!='buy':continue
                cost=B*entry+fee(B*entry);cash-=cost
                assert cash>=-1e-6 and risk*B<=budget*unit+.001
                endpos,sales,vals,dd,nums,gaps=self.simulate(q,B,mode,when,delay,frac,retain)
                held[q.sym]=(endpos,w,q.kind,next((leg[0] for leg in sales if leg[6]==100),10**8))
                assert len(held)<=cap and sum(z[1] for z in held.values())<=4
                cashlog[today]-=cost
                change=np.diff(vals,prepend=cost)
                upto=np.searchsorted(dd,endday,side='right')
                for di,z in zip(dd[:upto],change[:upto]):changes[di]+=z
                last=vals[upto-1]-cost
                first='';second='';final='open';sold='';gap=None;stub='';stubpnl=0
                for di,col,why,lot,px,money,left in sales:
                    if di>endday:break
                    when_s=date(di)
                    if why=='first':first=when_s
                    if why=='second':
                        second=when_s;gap=np.searchsorted(dd,di)-np.searchsorted(dd,nday(first))
                        assert mode=='old' or gap>=delay
                    if left==100:stub=when_s;stubpnl=last-(vals[np.searchsorted(dd,di)]-cost)
                    if left==0:final=why;sold=when_s
                    returned[di]+=money;cashlog[di]+=money
                    legs.append((dt,q.sym,when_s,col,why,lot,px,money,left))
                for i in range(upto):
                    if not nums[i]:continue
                    lo=np.searchsorted(days,dd[i]);hi=np.searchsorted(days,dd[i+1]) if i+1<upto else len(days)
                    for di in days[lo:hi]:
                        stocks[di]+=1
                        if nums[i]==100 and B>100:tails[di]+=1
                fills.append((dt,q.sym,q.kind,entry,B,entry-risk,risk*B,cost,first,second,gap,stub,stubpnl,sold,final,last,gaps))
        a=pd.DataFrame(fills,columns='buy sym kind entry qty stop initial_risk debit first second gap stub stub_change sold reason pnl fallback'.split())
        b=pd.DataFrame(orders,columns='buy sym kind status held score weakest stronger holdings'.split())
        l=pd.DataFrame(legs,columns='buy sym day bar reason qty price credit left'.split())
        z=pd.DataFrame(dict(day=self.cal[ns:ne],change=[changes[i] for i in days],cash=CASH+np.cumsum([cashlog[i] for i in days]),held=[stocks[i] for i in days],stub=[tails[i] for i in days]))
        z['nav']=CASH+z.change.cumsum();z['dd']=z.nav-np.maximum.accumulate(np.r_[CASH,z.nav])[1:]
        assert abs(z.nav.iloc[-1]-CASH-a.pnl.sum())<.001 and z.cash.min()>=-.001 and z.held.max()<=cap
        assert np.allclose(z.nav[z.held==0],z.cash[z.held==0],atol=.01)
        return a,b,l,z
