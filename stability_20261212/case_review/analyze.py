"""Fixed phase-2 slip cohort. Independent stop/exit reconstruction; no parameter changes."""
from pathlib import Path
import sys,json,hashlib
import pandas as pd
import numpy as np
D=Path(__file__).resolve().parent
ROOT=D.parent
sys.path.insert(0,str(ROOT))
from signals import load,dates
from simulate import inside
P=ROOT/'phase2'
def csv(df,name):
    df.to_csv(D/(name+'.csv'),index=False,encoding='utf-8-sig',float_format='%.9f')
def rnd(x):return round(float(x),6)
def build():
    syms=pd.read_csv(ROOT.parents[2]/'pipeline/lists/stocks.csv',dtype=str)
    names=dict(zip(syms.raw.str.zfill(6),syms.name))
    df=pd.read_csv(P/'archive_orders.csv',dtype={'sym':str})
    df=df[(df.scenario=='slip')&df.rule.isin(['base','base5'])&(df.d1>='2017')]
    a=pd.read_csv(P/'archive_anchors.csv',dtype={'sym':str}).query("d1 >= '2017'")
    lookup={(s.anchor,s.rule):s for s in df.itertuples()}
    assert len(lookup)==len(df) and len(a)==1702
    full=[]; fills=[]; pairs=[]
    for sym,g in a.groupby('sym'):
        x=load('archive',sym)
        day,o,h,l,c,v,raw=x
        ds=dates(day).tolist()
        for z in g.itertuples():
            i,j=ds.index(z.d0),ds.index(z.d1)
            p=float(max(h[i-60:i]))
            scale=raw[j]/c[j]
            start=i-12
            end=j+60
            assert end<len(ds)
            turn=None
            state='五根内未转强'
            for k in range(j+1,j+6):
                if l[k]<p:
                    state='等待中跌破前高';break
                if c[k]>c[k-1] and inside(c[k],p,c[i]):
                    turn=k
                    state='同股重叠';break
            item=dict(id=z.anchor,s=sym,n=names.get(sym,'') or '',i=i-start,j=j-start,p=rnd(p*scale),
                      c0=rnd(c[i]*scale),t=None if turn is None else turn-start)
            pair=dict(anchor=z.anchor,code=sym,name=item['n'],breakout=z.d0,confirm=z.d1,turn=ds[turn] if turn else '')
            for rule,key in [('base','a'),('base5','b')]:
                r=lookup.get((z.anchor,rule))
                d=turn if key=='b' else j
                reason=(state if key=='b' else '同股重叠') if r is None else dict(outside='开盘不在价带',slippage='滑点后超界',no_next_bar='次日无行情',fill='已成交')[r.status]
                rec=dict(why=reason,r=0)
                if r is not None:
                    assert d is not None and r.decision==ds[d] and np.allclose([p,r.ceiling],[r.pivot,c[i]])
                    if r.status!='no_next_bar':
                        rec.update(at=d+1-start,op=rnd(o[d+1]*scale))
                if r is not None and r.fill:
                    b=d+1
                    assert ds[b]==r.buy
                    E=o[b]*1.001
                    risk=E-p
                    assert inside(E,p,c[i]) and np.isclose(E,r.price)
                    peak=E
                    stop=p
                    pending=False
                    for u in range(b,len(ds)):
                        if pending or l[u]<stop or u>=end:
                            if u==b or v[u]<=0 or (h[u]<=l[u] and c[u]<c[u-1]):
                                pending=True;continue
                            exit0=o[u] if pending else min(o[u],stop) if l[u]<stop else c[u]
                            break
                        peak=max(peak,c[u]);stop=max(p,peak*.85)
                    X=exit0*.999
                    R=(X-E-.002*E)/risk
                    assert ds[u]==r.sell and abs(R-r.net)<1e-7,(z.anchor,r.sell,ds[u],R,r.net)
                    label={'time':'60根到期','entry_break':'买入日破位，次日开盘退出','stop':'初始止损','trail':'移动退出','locked':'延后退出'}[r.reason]
                    if r.reason in ('stop','trail') and o[u]<stop-1.e-8:label='跳空'+label
                    rec.update(why=label,b=b-start,e=u-start,bp=rnd(E*scale),ep=rnd(X*scale),r=rnd(R),w=rnd(risk/E))
                    peak_r=(peak-E)/risk
                    fills.append(dict(anchor=z.anchor,sym=sym,name=item['n'],rule=rule,year=int(ds[b][:4]),d0=z.d0,d1=z.d1,
                        buy=ds[b],sell=ds[u],entry=E*scale,exit=X*scale,price_buy_raw=E*raw[b]/c[b],price_sell_raw=X*raw[u]/c[u],
                        stop=p*scale,width=risk/E,net=R,net_pct=R*risk/E,hold=u-b+1,reason=label,kind=r.reason,
                        peak_close_r=peak_r,gain3=R>=3,early_fail=(u-b<5 and R<0),early_break=min(l[b:b+5])<p,
                        after3=(u<end and max(c[u+1:end+1])>=E+3*risk),first_break=l[b]<p,
                        giveback3=(peak_r>=3 and R<=0),planned=r.planned,delay=r.delay))
                    end=max(end,u)
                item[key]=rec
                pair[key+'_why']=rec['why']
                pair[key+'_buy']=r.buy if 'b' in rec else ''
                pair[key+'_sell']=r.sell if 'b' in rec else ''
                pair[key+'_net']=r.net if 'b' in rec else 0.
            pair['group']=('两者成交' if pair['a_buy'] else '仅转强成交') if pair['b_buy'] else ('仅原策略成交' if pair['a_buy'] else '均未成交')
            pair['delta']=pair['b_net']-pair['a_net']
            item['g']=pair['group']
            item['bars']=[[date,*[round(float(y*scale),5) for y in bar]] for date,bar in zip(ds[start:end+1],x[1:5,start:end+1].T)]
            full.append(item);pairs.append(pair)
    full.sort(key=lambda q:(q['bars'][q['j']][0],q['s']))
    (D/'data.json').write_text(json.dumps(full,ensure_ascii=False,allow_nan=False,separators=(',',':')),encoding='utf8')
    df=pd.DataFrame(fills)
    pairs=pd.DataFrame(pairs)
    csv(df,'trades');csv(pairs,'pairs')
    return df,pairs

def dist(g):
    r=g.net
    return dict(n=len(g),net=r.sum(),avg=r.mean(),med=r.median(),win=(r>0).mean(),g3=g.gain3.sum(),win_avg=r[r>0].mean(),loss_avg=r[r<0].mean(),
        early=g.early_fail.mean(),pb5=g.early_break.mean(),first=g.first_break.mean(),giveback=g.giveback3.sum(),
        post=g[g.net<0].after3.mean(),p3=(g.peak_close_r>=3).sum(),loss_n=(r<0).sum(),
        max=r.max(),exbest=r.sum()-r.max(),ex3=r.sort_values().iloc[:-3].sum(),small=r[r<3].sum(),
        net_pct=g.net_pct.mean(),median_hold=g.hold.median(),width=g.width.mean())

def analyze(df,pairs):
    out=[]
    for name,g in df.groupby('rule'):
        for y,m in g.groupby('year'):out.append(dict(rule=name,year=str(y),**dist(m)))
        for y,m in [('全段',g),('去2025',g[g.year!=2025])]:out.append(dict(rule=name,year=y,**dist(m)))
    a=pd.DataFrame(out)
    csv(a,'distribution')
    print(a[['rule','year','n','net','avg','win','med','g3','early','max','exbest','ex3']].round(3).to_string(index=False))
    print(a[a.year.isin(['全段','去2025','2025'])].round(4).to_string(index=False))
    ref=pd.read_csv(P/'annual.csv')
    ref=ref[(ref.source=='archive')&(ref.start==2017)&(ref.scenario=='slip')&(ref.rule!='combo5')]
    for r in ref.itertuples():
        rec=a[(a.rule==r.rule)&(a.year==str(r.date))].iloc[0]
        assert np.isclose(r.net,rec.net) and r.n==rec.n and r.big==rec.g3
    chunks=[]
    for scope,s in [('全部',pairs),('剔除2025',pairs[~pairs.confirm.str.startswith('2025')]),*list(pairs.groupby(pairs.confirm.str[:4]))]:
        for label,g in s.groupby('group'):
            chunks.append(dict(scope=scope,group=label,n=len(g),original=g.a_net.sum(),wait=g.b_net.sum(),delta=g.delta.sum(),
                               loss_avoided=-g.loc[g.a_net<0,'a_net'].sum(),positive=g.loc[g.a_net>0,'a_net'].sum()))
    ch=pd.DataFrame(chunks)
    print(ch[ch.scope.isin(['全部','剔除2025','2025','2024'])].round(3).to_string(index=False))
    csv(ch,'decomposition')
    both=df[df.rule=='base'].merge(df[df.rule=='base5'],on='anchor',suffixes=('_a','_b'))
    print('both',len(both),'common_exit',(both.sell_a==both.sell_b).sum(),'price up',(both.entry_b>both.entry_a).sum(),'price down',(both.entry_b<both.entry_a).sum(),'pct',both.net_pct_a.mean(),both.net_pct_b.mean())
    print('why',pairs.groupby(['group','b_why']).a_net.agg(['size','sum']).round(3).head(24))
    print('exit',df.groupby(['rule','kind']).net.agg(['size','sum']).round(3))
if __name__=='__main__':
    analyze(*build())
