from prepare7 import *
import account as ac
ac.D=D
from account import Test,START,END,CASH,minlot,sized,fee,strength,key,nday,date,sig,np,pd
from evaluate6 import stats
from market6 import write
from types import SimpleNamespace as Box
from functools import lru_cache
import gc
class Engine(Test):
    def __init__(self,tag,more=False):
        super().__init__(tag)
        for suffix in (['break20','dip'] if more=='dip' else ['break20'] if more else []):
            import pickle
            with open(D/(tag+('_more.cache' if suffix=='break20' else '_dip.cache')),'rb') as fp:
                while True:
                    try:s,x=pickle.load(fp)
                    except EOFError:break
                    self.data[s]=x
            by=dict(self.byday)
            xtra=pd.read_csv(D/(tag+'_'+suffix+'.csv'),dtype={'sym':str})
            xtra.index+=max(self.market)+1
            for q in xtra.itertuples():
                if q.morning<.4:continue
                x,a,_,_=self.data[q.sym];j=np.searchsorted(x[0],nday(q.buy))
                self.market[q.Index]=(j,strength(x,a,j))
                by.setdefault(q.buy,[]).append(q)
            other=pd.read_csv(D/(('factor' if tag=='archive' else 'archive')+'_'+suffix+'.csv'),dtype={'sym':str})
            self.common.update(sig(q) for q in other.itertuples() if q.morning>=.4)
            self.byday=sorted(by.items())
        f=pd.read_csv(D.parent/(tag+'_market.csv'))
        self.breadth3=f.m20.rolling(3).mean().shift(1).to_numpy()
        self.green=self.breadth3>.50
        self.breadth=f.m20.shift(1).to_numpy()
        self.days=dict(self.byday)
        self.feat={}
        for s,(x,a,ma,m10) in self.data.items():
            d,o,h,l,c,v,r=x
            prev=np.roll(c,1)
            tr=np.maximum(h,prev)-np.minimum(l,prev)
            atr=pd.Series(tr).rolling(20).mean().to_numpy()
            trend=(c>m10)&(m10>np.roll(m10,3))
            strong=trend&(ma>np.roll(ma,5))&(m10>ma)
            # Maximum advance from a prior low inside the trailing 20 days, plus current extension.
            prior=pd.Series(l).rolling(10).min().shift().to_numpy()
            burst=pd.Series(h/prior-1).rolling(10).max().to_numpy()
            self.feat[s]=(atr,trend,strong,burst)
    def state(self,s,j):
        x,a,ma,m10=self.data[s];at,up,strong,burst=self.feat[s]
        px=a[j,0,3]
        return strength(x,a,j),bool(up[j-1]),bool(strong[j-1]),max(burst[j-1]/.35,(px/x[4,j-5]-1)/.18,(px/ma[j-1]-1)/.18)
    def walk7(self,start=START,end=END,when='now',pool='base',switch='strict',gap=.08,katr=3,trail='wide',adapt=True,rank='mix',filt='all',soft=True,agree=False,skip=(),fast=False,hot=1.,maxhold=4,extra_weight=.25,signal_floor=.4,capcore=None,frac=2/3,shortage=0,satellite=0,style='calm',swing=3,block=(),riskbg=False,take=1.,basis=None):
        cash=CASH;held={};sales=[];stats7=[];swaps=[];nav=[];events=[];skipped=[];opens=[];prevnet=CASH
        slip=.002 if when=='slip' else .001;m=2 if when=='late' else 1
        def sell(p,price,amount,why,col):
            nonlocal cash
            assert dt>p.buy and amount<=p.qty and amount%100==0 and (amount>=p.mini or amount==p.qty)
            px=price*p.scale*(1-slip);gross=px*amount;value=gross-fee(gross)
            cash+=value;p.real+=value;p.qty-=amount
            sales.append((p.buy,p.sym,dt,col,why,amount,px,value,p.qty,p.stop*p.scale,p.line*p.scale))
            if why=='first':p.first=dt
            if why=='trail2':p.second=dt
            if p.qty==100:p.stub=dt
            if not p.qty:
                held.pop(p.sym)
                finish(p,why,dt,0.)
        def finish(p,why,day,remaining):
            stats7.append((p.buy,p.sym,p.kind,p.entry*p.scale,p.size,p.pivot*p.scale,p.initial,p.cost,p.first,p.second,p.stub,day,why,p.real+remaining-p.cost,p.rotated,p.missing))
        def mark(p):
            value=p.mark*p.scale*p.qty*(1-slip)
            return value-fee(value)
        def bars(p,begin,last):
            x,a,ma,avg=self.data[p.sym];j=p.j
            if j<0:return
            for col in range(begin,last):
                op,high,low,close=a[j,col]
                miss=not np.isfinite(op+low+high+close)
                if miss:
                    if col!=3:continue
                    op,high,low,close=x[1:5,j];p.missing+=1
                if p.buy==dt:
                    if low<p.stop:p.pending=True
                    continue
                if p.pending or low<p.stop or (p.fade and col==0):
                    if x[5,j]<=0 or (x[2,j]<=x[3,j] and x[4,j]<x[4,j-1]):
                        p.pending=True;return
                    why='delayed' if p.pending else ('fade' if p.fade else 'protect')
                    px=op if p.pending or p.fade else min(op,p.stop)
                    sell(p,px,p.qty,why,col);return
                if miss:continue
                if p.first and not p.second and p.line>p.stop and low<p.line and p.qty-100>=p.mini:
                    sell(p,min(op,p.line),p.qty-100,'trail2',col)
                if not p.first and high>=p.target:
                    shares=sized(p.size*(.8 if satellite and p.kind!='base' else frac),p.qty,p.mini,100)
                    if shares:sell(p,p.target,shares,'first',col)
                if j-p.b>=60 and col==3 and not p.first:
                    sell(p,close,p.qty,'time',col);return
        carry=[]
        for idx in range(np.searchsorted(self.cal,start),np.searchsorted(self.cal,end,side='right')):
            dt=self.cal[idx];today=self.ds[idx];bull=bool(self.green[idx])
            if when.startswith('breadth'):
                m=3 if self.breadth3[idx]>float(when[7:]) else (2 if bull else 1)
            if when=='laterCost':m=3 if bull else 1;slip=.002
            if when in ('green14','doubled','lag'):
                m=(3 if bull else 2) if when=='lag' else ((3 if when=='green14' else 2) if bull else 1)
                slip=.002 if when=='doubled' else .001
            if when in ('greenPM','redPM','pm','pmCost','last'):
                m=3 if when=='last' else 2 if when in ('pm','pmCost') or bull==(when=='greenPM') else 1
                slip=.002 if when=='pmCost' else .001
            if when=='next':m=2
            booked=set(held);initial_cash=cash
            for p in list(held.values()):
                x=self.data[p.sym][0]
                j=p.b+1 if p.last==p.b else p.last+1
                if j>=len(x[0]) or x[0,j]!=today:p.j=-1;continue
                p.j=j;p.last=j
                bars(p,0,1)
            from_open=0
            for q,weight in carry:
                j=self.market[q.Index][0]+1
                x,h,_,_=self.data[q.sym]
                if j>=len(h) or x[0,j]!=today or q.sym in booked or len(booked)>=maxhold:continue
                op=h[j,0,0];ep=op*(1+slip)
                if not (np.isfinite(op) and ac.inside(ep,q.pivot,q.ceiling) and ac.inside(op,q.pivot,q.ceiling)):continue
                scale=x[6,j]/x[4,j];entry=ep*scale;risk=(ep-q.pivot)*scale
                qty=int(min(3000*weight/risk,min(75000,initial_cash)/(entry*1.001))/100)*100
                cost=qty*entry+fee(qty*entry)
                if qty<minlot(q.sym) or cost>initial_cash or cost>75000:continue
                p=Box(sym=q.sym,buy=dt,kind=q.kind,entry=ep,size=qty,qty=qty,initial=qty*risk,cost=cost,b=j,j=j,last=j,
                    pivot=q.pivot,stop=q.pivot,line=0.,target=2*ep-q.pivot,peak=ep,mini=minlot(q.sym),scale=scale,real=0.,
                    first='',second='',stub='',pending=False,fade=False,rotated=False,missing=0)
                cash-=cost;initial_cash-=cost;held[q.sym]=p;booked.add(q.sym);from_open+=1
                bars(p,0,1)
            carry=[]
            old={}
            for s,p in held.items():
                if p.j>=0:
                    st=self.state(s,p.j)
                    if st[0] is not None:old[s]=st
            available=maxhold-len(booked)
            if capcore is not None:available=min(available,capcore-len(booked)+sum(bool(p.stub) and p.stub<dt for p in held.values()))
            pick=[];replace=None;offer=None
            if dt not in skip and dt in self.days:
                choices=[]
                for q in self.days[dt]:
                    if q.sym in booked or q.d0<start or q.morning<signal_floor or (agree and q.d0>='2024-01-01' and sig(q) not in self.common):continue
                    if q.kind=='dip' and pool not in ('reversal','onlydip'):continue
                    if pool=='onlydip' and q.kind!='dip':continue
                    if pool=='reversal' and q.kind=='extra':continue
                    if pool=='base' and q.kind!='base':continue
                    if q.kind=='break20' and pool not in ('break20','volume','joint','all'):continue
                    if pool in ('break20','volume','joint') and q.kind=='extra':continue
                    if pool=='volume' and q.kind=='break20' and q.vol>=1:continue
                    if pool=='extra' and q.kind!='extra':continue
                    st=self.state(q.sym,self.market[q.Index][0])
                    if filt=='cycle' and q.kind=='base' and not bull:continue
                    if satellite and q.kind!='base':
                        if st[3]>=hot:continue
                        if style=='lowvol' and q.vol>=1:continue
                        if style=='highvol' and q.vol<1:continue
                        if style=='green' and not bull:continue
                        if style=='red' and bull:continue
                        if style=='rebound' and q.morning<.5:continue
                        if style=='steady' and not .005<=q.hour_ret<.02:continue
                        if style=='dip' and st[1]:continue
                        if style=='rise' and not st[1]:continue
                        if style=='new' and st[0]>.05:continue
                        if style=='quiet' and q.hour_ret>.015:continue
                        if style in ('shock','support','smallRange','recover','normal','baseline','near','far'):
                            if bull:continue
                            x,h,ma,avg=self.data[q.sym];j=self.market[q.Index][0]
                            px=h[j,0,3];at=self.feat[q.sym][0][j-1]
                            if style=='shock' and px>ma[j-1]-at:continue
                            if style=='support' and px<x[4,j-60:j].mean():continue
                            if style=='smallRange' and at>.04*px:continue
                            if style=='recover' and px<=h[j-1,-1,1]:continue
                            if style=='normal' and px<ma[j-1]-2*at:continue
                            if style=='near' and px<ma[j-1]-1.75*at:continue
                            if style=='far' and px<ma[j-1]-2.25*at:continue
                        if style=='rally' and (q.morning<.5 or st[1]):continue
                    if pool=='joint' and q.kind=='break20' and (not bull or st[3]>=hot):continue
                    if filt=='bull' and not bull:continue
                    if filt=='up' and not st[1]:continue
                    if filt=='phase' and not (bull or st[2]):continue
                    if filt=='calm' and st[3]>=hot:continue
                    if q.kind=='extra' and pool=='guard' and (not bull or st[3]>=hot or not st[1]):continue
                    choices.append((q,st))
                main=[u for u in choices if u[0].kind=='base']
                choices=main or list({u[0].sym:u for u in choices}.values())
                addon=satellite and not main
                if addon:
                    quota=satellite
                    if satellite=='bounce':quota=3 if choices and choices[0][0].morning>.5 else 2
                    if satellite=='cap':quota=2 if self.breadth[idx]<.35 else 3
                    if satellite=='deep':quota=3 if self.breadth[idx]<.35 else 2
                    if satellite=='vacant':quota=3 if all(p.kind!='base' for p in held.values()) else 2
                    available=max(0,min(available,quota-sum(p.kind!='base' for p in held.values())))
                def order(u):
                    q,st=u
                    if rank=='trend':return (-int(st[2]),st[3]>=hot,abs(q.hour_ret-.0125),key(q.sym))
                    if rank=='quiet' and q.kind!='base':return (st[3],abs(q.hour_ret-.0125),key(q.sym))
                    if rank=='lead' and q.kind!='base':return (-st[0],key(q.sym))
                    if rank=='wash' and q.kind!='base':return (st[0],key(q.sym))
                    if rank=='tight' and q.kind!='base':return (1-q.pivot/self.data[q.sym][1][self.market[q.Index][0],0,3],key(q.sym))
                    if rank=='early':return (st[3]>=hot,abs(st[0]-.05),key(q.sym))
                    return (abs(q.hour_ret-.0125),key(q.sym))
                choices.sort(key=order)
                if choices:
                    strongday=len(choices)>=2 and choices[0][0].morning>.5
                    if available>0:pick=choices[:min(available,2 if strongday else 1)]
                    elif switch!='off' and len(held)==len(booked) and not addon and dt not in block:
                        targets=[s for s in old if not held[s].first and held[s].qty>100 and not held[s].pending and not old[s][1]]
                        if targets:
                            replace=min(targets,key=lambda s:old[s][0])
                            eligible=[(q,st) for q,st in choices if st[1] and st[0]-old[replace][0]>=gap and (switch=='unfiltered' or st[3]<hot)]
                            if switch=='bull':eligible=[u for u in eligible if bull and u[1][2]]
                            if switch=='patient':eligible=[u for u in eligible if u[1][2] and held[replace].j-held[replace].b>=5]
                            if eligible:
                                offer=max(eligible,key=lambda u:u[1][0])
                                pick=[offer]
                            else:replace=None
                    if available<=0:skipped.append((dt,len(choices),sum(v[1][3]>=hot for v in choices),replace))
            if m>=2:
                for p in list(held.values()):bars(p,1,m)
            for q,st in pick:
                if when=='next' and bull:
                    assert not replace
                    j=self.market[q.Index][0];h=self.data[q.sym][1]
                    if np.isfinite(h[j,:,2]).all() and min(h[j,:,2])>=q.pivot:
                        w=.5 if strongday else .25
                        if soft and old and st[0]<=min(v[0] for v in old.values()):w*=.5
                        carry.append((q,w))
                    continue
                if when=='next' and from_open>=2:break
                deal=self.price(q,when) if when in ('now','late','slip') else None
                if when not in ('now','late','slip'):
                    x,h,_,_=self.data[q.sym];j=self.market[q.Index][0];op=h[j,m,0];ep=op*(1+slip)
                    if min(h[j,:m,2])>=q.pivot and np.isfinite(h[j,:m,2]).all() and ac.inside(ep,q.pivot,q.ceiling) and ac.inside(op,q.pivot,q.ceiling):
                        deal=(ep*x[6,j]/x[4,j],(ep-q.pivot)*x[6,j]/x[4,j])
                if not deal:continue
                entry,risk=deal
                weight=(.5 if strongday else .25) if q.kind=='base' else extra_weight
                if riskbg and not bull:weight*=.5
                if soft and old and st[0]<=min(v[0] for v in old.values()):weight*=.5
                qty=int(min(3000*weight/risk,min(75000,initial_cash)/(entry*1.001))/100)*100
                if qty<minlot(q.sym):continue
                cost=qty*entry+fee(qty*entry)
                if cost>initial_cash or cost>75000:continue
                if replace:
                    p=held.get(replace)
                    if not p or p.first or p.pending:continue
                    op=self.data[replace][1][p.j,m,0]
                    if not np.isfinite(op) or op<=p.stop:continue
                    swaps.append((dt,replace,q.sym,p.buy,old[replace][0],st[0],st[0]-old[replace][0],st[3],bull,st[2],p.qty,op*p.scale))
                    sell(p,op,p.qty,'switch',m)
                cash-=cost;initial_cash-=cost
                from_open+=1
                j=self.market[q.Index][0];x=self.data[q.sym][0];scale=x[6,j]/x[4,j];E=entry/scale
                held[q.sym]=Box(sym=q.sym,buy=dt,kind=q.kind,entry=E,size=qty,qty=qty,initial=qty*risk,cost=cost,b=j,j=j,last=j,
                    pivot=q.pivot,stop=q.pivot,line=0.,target=E+(take if satellite and q.kind!='base' else 1.)*(E-q.pivot),peak=E,mini=minlot(q.sym),scale=scale,real=0.,
                    first='',second='',stub='',pending=False,fade=False,rotated=bool(replace),missing=0)
                assert len(held)<=maxhold and cash>=0
            for p in list(held.values()):
                bars(p,m,4)
                if not p.qty or p.j<0:continue
                x,a,ma,avg=self.data[p.sym];at,up,trend,_=self.feat[p.sym];j=p.j
                p.mark=x[4,j];p.peak=max(p.peak,p.mark)
                if p.first and not p.second:
                    mult=katr+(1 if adapt and bull and trend[j] else 0)
                    p.line=max(p.line,p.peak-mult*at[j])
                    if basis:p.line=max(p.line,p.peak*(1-basis))
                normal=.85*p.peak
                if trail=='trend' and not trend[j]:normal=max(normal,p.peak-3*at[j])
                if trail=='swing':normal=max(normal,p.peak-3*at[j])
                if trail=='quick' and not trend[j]:normal=max(normal,p.peak-2*at[j])
                if trail=='short' and p.kind=='extra':normal=max(normal,p.peak-2*at[j])
                if trail in ('trend','swing','quick','short') and p.first and not p.stub:normal=.85*p.peak
                weak20=trail=='slow' and (p.mark<ma[j] or ma[j]<ma[j-5])
                if trail in ('leader','persistent','stock'):
                    if trend[j] and (trail=='stock' or p.mark>=np.max(x[4,j-59:j+1])):
                        p.leader=True
                    weak20=p.kind!='base' or not getattr(p,'leader',False) or (trail=='persistent' and ma[j]<ma[j-5])
                if (trail in ('tight','turn','pulse') or (trail in ('runner','slow') and p.kind!='base') or weak20) and p.first:
                    if p.stub:
                        dist=3.5 if trend[j] and bull else (2 if trail in ('tight','leader','persistent','stock') else 1.4)
                        normal=max(normal,p.peak-dist*at[j])
                    elif not trend[j] and trail in ('turn','pulse'):
                        p.line=max(p.line,p.peak-1.2*at[j])
                if trail=='pulse' and not p.first and j-p.b>=2 and not trend[j]:
                    normal=max(normal,p.peak-1.6*at[j])
                p.stop=max(p.stop,normal)
                if fast and not p.first and not up[j] and j-p.b>=2 and p.mark<p.entry:p.fade=True
                if shortage and not p.first and j-p.b+1>=shortage and not trend[j]:p.fade=True
                if satellite and p.kind!='base':
                    if not p.first and j-p.b+1>=swing and (not trend[j] or p.mark<p.entry):p.fade=True
                    if p.first:
                        p.line=max(p.line,p.peak-(2.4 if trend[j] and bull else 1.1)*at[j])
                        if p.stub:normal=max(normal,p.peak-(3 if trend[j] else 1.5)*at[j])
                    if not p.first and not trend[j] and j>p.b:normal=max(normal,p.peak-1.5*at[j])
                    p.stop=max(p.stop,normal)
                if dt==p.buy:opens.append((dt,p.sym,p.qty,st[0] if len(pick)==1 else self.state(p.sym,p.j)[0],bull))
                if p.first:events.append((dt,p.sym,p.buy,p.line*p.scale,p.stop*p.scale,p.mark*p.scale,p.qty,bull,bool(trend[j])))
            net=cash+sum(mark(p) for p in held.values())
            nav.append((dt,cash,net,net-prevnet,len(held),sum(bool(p.stub) for p in held.values()),bull,self.breadth[idx]))
            prevnet=net
        for p in held.values():finish(p,'open','',mark(p))
        a=pd.DataFrame(stats7,columns='buy sym kind entry qty stop initial_risk debit first second stub sold reason pnl switched missing'.split())
        a['gap']=[self.idays[y]-self.idays[x] if y else np.nan for x,y in zip(a['first'],a.second)]
        z=pd.DataFrame(nav,columns='day cash nav change held stub bull breadth'.split())
        z['dd']=z.nav-np.maximum.accumulate(np.r_[CASH,z.nav])[1:]
        l=pd.DataFrame(sales,columns='buy sym day bar reason qty price credit left stop line'.split())
        r=pd.DataFrame(swaps,columns='day old new original oldscore newscore gap heat green strong qty oldopen'.split())
        b=pd.DataFrame(events,columns='day sym buy trail stop close qty green strong'.split())
        assert abs(z.nav.iloc[-1]-CASH-a.pnl.sum())<.001 and a.groupby('buy').initial_risk.sum().max()<=3000.001
        assert len(r)==sum(l.reason=='switch') and not a.duplicated(['buy','sym']).any()
        return a,l,z,r,b
def metrics(out):
    a,l,z,r,b=out
    mock=pd.DataFrame({'status':[],'stronger':pd.Series([],dtype=bool)})
    info=stats(a.assign(stub_change=0),mock,l,z)
    info.update(supp_n=sum(a.kind!='base'),supp_net=a[a.kind!='base'].pnl.sum())
    for field in ['stub_change','full_stronger','reject','badlot']:info.pop(field)
    info.update(swaps=len(r),rotated=a[a.switched].pnl.sum(),lost=a[a.reason=='switch'].pnl.sum(),x100=sum(a.stub!=''),above8=sum(a.groupby(a.buy.str[:7]).size()>=8))
    return info
