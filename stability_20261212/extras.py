"""Post hoc expansion hypotheses, separate from signal filters. Offline caches only."""
from simulate import simulate,inside
from signals import D,load,mean,dates,np,pd
from metrics import study
import sys
def setups(x):
    day,o,h,l,c,v,raw=x
    ph=np.roll(pd.Series(h).rolling(60).max().to_numpy(),1)
    ph[0]=np.nan
    pc=np.roll(c,1)
    bad=np.cumsum((c/pc<.72)|(c/pc>1.38))
    tr=np.maximum(h-l,np.maximum(abs(h-pc),abs(l-pc)))
    tr[0]=h[0]-l[0]
    vol=mean(v,20)
    atr=mean(tr,20)
    dry=(v<=.75*vol)&(tr<=.70*atr)&(mean(tr,5)<=.85*atr)
    idx=np.flatnonzero((c>ph)&(pc<=np.roll(ph,1))&(np.arange(len(c))>=62))
    for i in idx:
        if bad[i]!=bad[i-61]: continue
        p=ph[i]
        if inside(c[i],p,np.inf): yield 'fresh',i,i,p
        available={'lift','afterdry','reclaim','inside'}
        seen_dry=under=False
        for j in range(i+1,min(i+26,len(c))):
            if bad[j]!=bad[i] or l[j]<.95*p: break
            under=under or l[j]<p
            if under: available&={'reclaim'}
            if not available: break
            band=inside(c[j],p,c[i])
            if band and not under and 'inside' in available:
                yield 'inside',i,j,p
                available.remove('inside')
            if band and c[j]>pc[j]:
                if under:
                    yield 'reclaim',i,j,p
                    break
                if 'lift' in available:
                    yield 'lift',i,j,p
                    available.remove('lift')
                if seen_dry and 'afterdry' in available:
                    yield 'afterdry',i,j,p
                    available.remove('afterdry')
            seen_dry=seen_dry or (dry[j] and c[j]<c[i] and p<c[j]<=p/.95)

def expanded(tag):
    market=pd.read_csv(D/(tag+'_market.csv')).set_index('date')
    out=[]
    fs=sorted((D/tag).glob('*.npy'))
    for n,path in enumerate(fs):
        x=load(tag,path.stem)
        day,o,h,l,c,v,raw=x
        ds=day.astype(int).astype('datetime64[D]').astype(str)
        for rule,i,j,p in setups(x):
            if j+60>=len(c) or not inside(o[j+1],p,np.inf if rule=='fresh' else c[i]):continue
            if o[j+1]>=1.048*c[j]:continue
            for variant in ['base','tight']:
                t=simulate(x,j+1,j+60,p,variant)
                out.append((rule+'_'+variant,path.stem,ds[i],ds[j],ds[j+1],ds[t['sell']],ds[j+60],
                         t['gross'],t['fee'],t['width'],t['delay'],c[j]/c[j-60]-1))
        if (n+1)%1500==0: print(n+1,len(out),flush=True)
    d=pd.DataFrame(out,columns='rule sym d0 d1 buy sell horizon gross fee width delay rs60'.split())
    d=d.join(market[['m20','m60','improve','med60']],on='d1')
    d['net']=d.gross-.002*d.fee
    d['stress']=d.gross-.004*d.fee
    d.to_parquet(D/(tag+'_broad.parquet'),index=False)
    print('Expanded events',len(d),flush=True)

def turn(tag):
    e=pd.read_parquet(D/(tag+'_events.parquet'))
    mac=pd.read_csv(D/(tag+'_market.csv')).set_index('date')
    out=[]
    for sym,g in e.groupby('sym'):
        x=load(tag,sym)
        day,o,h,l,c,v,_=x
        ds=dates(day)
        for t in g.itertuples():
            i,j,p=t.i,t.j,t.pivot
            if j+60>=len(c):continue
            for k in range(j+1,j+6):
                if l[k]<p:break
                if c[k]>c[k-1] and inside(c[k],p,c[i]):
                    b=k+1
                    if inside(o[b],p,c[i]):
                        for mode in ['base','tight','half','combo','ma10']:
                            y=simulate(x,b,j+60,p,mode)
                            out.append((mode,sym,ds[i],ds[j],ds[k],ds[b],ds[y['sell']],ds[j+60],k-j,
                                        y['gross'],y['fee'],y['delay'],p,o[b],c[k],c[i],v[k]/mean(v,20)[k],l[b]<p))
                    break
    d=pd.DataFrame(out,columns='mode sym d0 d1 turn buy sell horizon wait gross fee delay pivot open_price turn_close close_t0 vr day1_break'.split())
    d['net']=d.gross-.002*d.fee
    d['stress']=d.gross-.004*d.fee
    d=d.join(mac[['m20','m60','improve','up']],on='turn')
    d.to_parquet(D/(tag+'_turn.parquet'),index=False)
    ref=pd.read_parquet(D/(tag+'_trades.parquet')).query("variant=='turn'").sort_values(['buy','sym','d0'])
    cmp=d[(d.wait<=3)&(d['mode']=='base')].sort_values(['buy','sym','d0'])
    assert np.allclose(ref.net,cmp.net)
def turn_variants(tag):
    t=pd.read_parquet(D/(tag+'_turn.parquet'))
    for kind,g in t.groupby('mode'):
        for wait in (1,2,3,5):
            yield kind+str(wait),g[g.wait<=wait]
        if kind in ('base','tight','combo'):
            yield kind+'_m20',g[(g.wait<=3)&(g.m20>.50)]
            yield kind+'_improve',g[(g.wait<=3)&g.improve.eq(True)]
if __name__=='__main__':
    for tag in sys.argv[1:] or ['archive','factor']:
        turn(tag)
        study(tag,turn_variants(tag),'_turn')
        expanded(tag)
        study(tag,pd.read_parquet(D/(tag+'_broad.parquet')).groupby('rule'),'_broad')
