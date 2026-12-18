"""Offline breakout-retest replay. Costs and exit primitives match phase7 core."""
from build9 import D,protected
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
        self.populate()
    def state(self,s,j):
        x,a,ma,m10=self.data[s];at,up,strong,burst=self.feat[s]
        px=a[j,0,3]
        return strength(x,a,j),bool(up[j-1]),bool(strong[j-1]),max(burst[j-1]/.35,(px/x[4,j-5]-1)/.18,(px/ma[j-1]-1)/.18)
    def populate(self):
        self.all_days={}
        for day,rows in self.days.items():
            items=[]
            for q in rows:
                j=self.market[q.Index][0]
                st=self.state(q.sym,j)
                family=('first' if q.bar==0 else 'noon') if q.initial else 'repeat'
                if q.period!=60:family='p'+str(q.period)
                items.append((q,family,st))
            self.all_days[day]=items
    def walk(self,start=START,end=END,when='normal',groups=('first',),env='green',riskmode='legacy',rank='base',skip=(),maxhold=4,fill=False,clock='pm',low=.03,high=.08,trailmode='normal',policy='baseline'):
        selected=[];entered=set();audit=[]
        m=3 if when=='late' else 2
        slip=.002 if when=='cost' else .001
        katr=2;adapt=True;basis=.10;frac=2/3
        cash=CASH;held={};sales=[];stats7=[];swaps=[];nav=[];events=[];skipped=[];opens=[];prevnet=CASH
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
            stats7.append((p.buy,p.sym,p.kind,p.entry*p.scale,p.size,p.pivot*p.scale,p.initial,p.cost,p.first,p.second,p.stub,day,why,p.real+remaining-p.cost,p.rotated,p.missing,p.boost))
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
                    keep_more=(trailmode=='hold' and j>p.b and self.feat[p.sym][2][j-1] and x[4,j-1]>x[4,p.b] and x[4,j-1]>p.entry)
                    shares=sized(p.size*(.5 if keep_more else frac),p.qty,p.mini,100)
                    if keep_more and shares:p.boost=True
                    if shares:sell(p,p.target,shares,'first',col)
                if j-p.b>=60 and col==3 and not p.first:
                    sell(p,close,p.qty,'time',col);return
        for idx in range(np.searchsorted(self.cal,start),np.searchsorted(self.cal,end,side='right')):
            dt=self.cal[idx];today=self.ds[idx];bull=bool(self.green[idx])
            m=(1 if clock=='am' or (clock=='mixed' and not bull) else 2)+int(when=='late')
            booked=set(held);initial_cash=cash
            for p in list(held.values()):
                x=self.data[p.sym][0]
                j=p.b+1 if p.last==p.b else p.last+1
                if j>=len(x[0]) or x[0,j]!=today:p.j=-1;continue
                p.j=j;p.last=j
                bars(p,0,1)
            old=[self.state(sym,p.j)[0] for sym,p in held.items() if p.j>=0]
            old=[v for v in old if v is not None]
            available=maxhold-len(booked)
            choices={}
            if dt not in skip:
                for q,family,st in self.all_days.get(dt,[]):
                    if family not in groups or q.d0<start or (q.sym,q.d0) in entered:continue
                    if q.bar>=m-int(when=='late'):continue
                    x,h,ma,m10=self.data[q.sym];j=self.market[q.Index][0]
                    dist=x[4,j-1]/ma[j-1]-1
                    dry=q.volratio<1 and q.contraction<1
                    prime=low<dist<=high
                    ready=5<=q.age<=10
                    if env=='dryRed' and not bull and not (dry and q.age>=5 and dist<=high):continue
                    if env=='green' and not bull:continue
                    if q.sym in booked:continue
                    extra=family!='first'
                    if policy in ('contract','contractWatch') and not q.pull:continue
                    if policy=='shrink' and not q.progressive:continue
                    if policy=='touch' and q.levels<2:continue
                    if policy=='together' and not (q.levels>=2 and q.pull):continue
                    if extra:
                        if not bull or not q.pull:continue
                        if policy=='again' and not q.distinct:continue
                        if policy in ('watch','contractWatch') and not (q.progressive or (q.levels>=2 and q.dry)):continue
                        if policy=='rewash' and not (q.distinct and (q.progressive or q.levels>=2)):continue
                    order=(groups.index(family),q.d0)
                    if q.sym not in choices or order<choices[q.sym][0]:
                        choices[q.sym]=(order,q,family,st)
            for p in list(held.values()):bars(p,1,m)
            if choices:
                def priority(u):
                    order,q,family,st=u
                    if rank=='core':a=order[0]
                    elif rank=='votes':a=-int(bull and q.pull and q.levels>=2 and q.dry)
                    elif rank=='confirm':a=-int(q.pull)-int(q.progressive)-int(q.levels>=2)-int(q.dry)
                    else:a=0
                    return a,abs(q.hour_ret-.0125),key(q.sym)
                offered=sorted(choices.values(),key=priority)
                if policy in ('again','watch','rewash','also','contractWatch'):
                    primaries=[u for u in offered if u[2]=='first']
                    if primaries:offered=primaries
                    else:offered=offered[:1]
                strongday=len(offered)>=2 and offered[0][1].morning>.5
                used=0
                for pos,(_,q,family,st) in enumerate(offered):
                    log=dict(buy=dt,sym=q.sym,d0=q.d0,family=family,bar=q.bar,score=q.score,bull=bull,age=q.age,heat=st[3],volratio=q.volratio,contraction=q.contraction,dry=q.dry,eff=q.efficiency,initial=q.initial,period=q.period,status='skip',rank=pos+1,above=q.above,jump=q.jump)
                    log.update(stage=q.stage,stack=q.stackdays,levels=q.levels,nested=q.nested,progressive=q.progressive,pull=q.pull,turns=q.turns,distinct=q.distinct,vr2=q.vr2,ar2=q.ar2,down2=q.down2)
                    audit.append(log)
                    k=used if fill else pos
                    if k>=available:log['status']='slots';continue
                    if k>=(2 if strongday else 1):log['status']='quota';continue
                    deal=None
                    x,h,_,_=self.data[q.sym];j=self.market[q.Index][0];op=h[j,m,0];ep=op*(1+slip)
                    if min(h[j,:m,2])>=q.pivot and np.isfinite(h[j,:m,2]).all() and ac.inside(ep,q.pivot,q.ceiling) and ac.inside(op,q.pivot,q.ceiling):
                        deal=(ep*x[6,j]/x[4,j],(ep-q.pivot)*x[6,j]/x[4,j])
                    if not deal:log['status']='price';continue
                    entry,risk=deal
                    dist=x[4,j-1]/self.data[q.sym][2][j-1]-1
                    log['distance']=dist
                    prime=low<dist<=high
                    ready=5<=q.age<=10
                    if riskmode in ('legacy','tilt','guard','upweight'):
                        budget=1500 if strongday else 750
                        if old and st[0]<=min(old):budget*=.5
                        if riskmode!='legacy':
                            if not bull or q.score<2:budget*=.5
                            elif q.score>=3 and prime:budget=min(1500,budget*1.5)
                            elif riskmode in ('guard','upweight') and dist>high:budget*=.5
                        if riskmode=='upweight' and bull and q.stage=='early' and dist<=high:budget=min(budget*1.5,1500)
                    elif riskmode in ('second','initial','resonance','either'):
                        top=(q.stage=='early' and riskmode in ('initial','either')) or (q.pull and q.levels>=2 and q.dry and riskmode in ('resonance','either'))
                        budget=(1500 if top else 1000) if bull and dist<=high else 500
                    elif riskmode=='equal':budget=1000
                    elif riskmode=='market':budget=1500 if bull else 500
                    elif riskmode in ('early','validated','filtered','late'):
                        early=q.stage==('late' if riskmode=='late' else 'early')
                        if riskmode in ('validated','filtered'):early=early and q.pull
                        budget=1500 if early else 1000 if q.pull else 500
                        if riskmode=='filtered' and (not bull or dist>.08):budget=500
                    else:raise ValueError(riskmode)
                    log['budget']=budget
                    qty=int(min(budget/risk,min(75000,initial_cash)/(entry*1.001))/100)*100
                    if qty<minlot(q.sym):log['status']='lot';continue
                    cost=qty*entry+fee(qty*entry)
                    if cost>initial_cash or cost>75000:log['status']='cash';continue
                    log['status']='buy'
                    used+=1
                    entered.add((q.sym,q.d0))
                    cash-=cost;initial_cash-=cost
                    j=self.market[q.Index][0];x=self.data[q.sym][0];scale=x[6,j]/x[4,j];E=entry/scale
                    held[q.sym]=Box(sym=q.sym,buy=dt,kind=q.kind,entry=E,size=qty,qty=qty,initial=qty*risk,cost=cost,b=j,j=j,last=j,
                        pivot=q.pivot,stop=q.pivot,line=0.,target=E+(E-q.pivot),peak=E,mini=minlot(q.sym),scale=scale,real=0.,
                        first='',second='',stub='',pending=False,fade=False,rotated=False,missing=0,boost=False)
                    assert len(held)<=maxhold and cash>=0
            for p in list(held.values()):
                bars(p,m,4)
                if not p.qty or p.j<0:continue
                x,a,ma,avg=self.data[p.sym];at,up,trend,_=self.feat[p.sym];j=p.j
                p.mark=x[4,j];p.peak=max(p.peak,p.mark)
                if trailmode=='weak' and not p.first and j-p.b>=4 and not up[j] and p.mark<p.entry:p.fade=True
                if p.first and not p.second:
                    mult=katr+(1 if adapt and bull and trend[j] else 0)
                    p.line=max(p.line,p.peak-mult*at[j])
                    if basis:p.line=max(p.line,p.peak*(1-basis))
                normal=.85*p.peak
                if p.stub:normal=max(normal,p.peak-(3.5 if trend[j] and bull else 2)*at[j])
                p.stop=max(p.stop,normal)
                if p.first:events.append((dt,p.sym,p.buy,p.line*p.scale,p.stop*p.scale,p.mark*p.scale,p.qty,bull,bool(trend[j])))
            net=cash+sum(mark(p) for p in held.values())
            nav.append((dt,cash,net,net-prevnet,len(held),sum(bool(p.stub) for p in held.values()),bull,self.breadth[idx]))
            prevnet=net
        for p in held.values():finish(p,'open','',mark(p))
        a=pd.DataFrame(stats7,columns='buy sym kind entry qty stop initial_risk debit first second stub sold reason pnl switched missing boost'.split())
        a['gap']=[self.idays[y]-self.idays[x] if y else np.nan for x,y in zip(a['first'],a.second)]
        z=pd.DataFrame(nav,columns='day cash nav change held stub bull breadth'.split())
        z['dd']=z.nav-np.maximum.accumulate(np.r_[CASH,z.nav])[1:]
        l=pd.DataFrame(sales,columns='buy sym day bar reason qty price credit left stop line'.split())
        r=pd.DataFrame(swaps,columns='day old new original oldscore newscore gap heat green strong qty oldopen'.split())
        b=pd.DataFrame(events,columns='day sym buy trail stop close qty green strong'.split())
        assert abs(z.nav.iloc[-1]-CASH-a.pnl.sum())<.001 and a.groupby('buy').initial_risk.sum().max()<=3000.001
        assert len(r)==sum(l.reason=='switch') and not a.duplicated(['buy','sym']).any()
        self.log=pd.DataFrame(audit)
        a=a.merge(self.log[self.log.status=='buy'],on=['buy','sym'],validate='1:1')
        a['R']=a.pnl/a.initial_risk
        return a,l,z,r,b
def metrics(out):
    a,l,z,r,b=out
    mock=pd.DataFrame({'status':[],'stronger':pd.Series([],dtype=bool)})
    info=stats(a.assign(stub_change=0),mock,l,z)
    info.update(supp_n=sum(a.kind!='base'),supp_net=a[a.kind!='base'].pnl.sum())
    for field in ['stub_change','full_stronger','reject','badlot']:info.pop(field)
    info.update(swaps=len(r),rotated=a[a.switched].pnl.sum(),lost=a[a.reason=='switch'].pnl.sum(),x100=sum(a.stub!=''),above8=sum(a.groupby(a.buy.str[:7]).size()>=8))
    return info
