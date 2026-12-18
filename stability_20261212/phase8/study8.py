from engine8 import *
def inspect(e):
    rows=[]
    for dt,items in e.all_days.items():
        if dt>END:continue
        bull=e.green[e.idays[dt]]
        for q,f,st in items:
            x,h,ma,m10=e.data[q.sym];j=e.market[q.Index][0]
            c=x[4]
            if j+20>=len(c) or x[0,j+20]>nday(END):continue
            if not np.isfinite(h[j,:2,2]).all() or min(h[j,:2,2])<q.pivot:continue
            op=h[j,2,0];ep=op*1.001
            if not (ac.inside(ep,q.pivot,q.ceiling) and ac.inside(op,q.pivot,q.ceiling)):continue
            if not np.isfinite(h[j,2:,2]).all():continue
            r=ep-q.pivot
            lows=np.r_[min(h[j,2:,2]),x[3,j+1:j+21]]
            highs=x[2,j+1:j+21]
            stop=np.flatnonzero(lows<q.pivot)
            n=stop[0] if len(stop) else 21
            mfe=max(0,max(highs[:max(0,n-1)],default=ep)-ep)/r
            up=e.feat[q.sym][2]
            streak=np.count_nonzero(up[j-10:j])
            rows.append(dict(buy=dt,sym=q.sym,d0=q.d0,period=q.period,initial=q.initial,family=f,bull=bull,age=q.age,score=q.score,eff=q.efficiency,
                heat=st[3],daysStrong=streak,market=e.breadth3[e.idays[dt]],close20=c[j-1]/ma[j-1]-1,above=q.above,
                shrink=(q.volratio<1 and q.contraction<1),dry=q.dry,vr=q.volratio,ar=q.contraction,
                advance=q.jump,ret5=c[j+4]/ep-1,ret20=c[j+20]/ep-1,hit1=mfe>=1,hit3=mfe>=3,
                quick=n<=2,still=up[j:j+5].mean(),alive=n>5,rs=st[0],mfe=mfe))
    df=pd.DataFrame(rows).sort_values(['buy','sym','d0'])
    return df.assign(tag=e.tag)
if __name__=='__main__':
    frames=[]
    for tag in ['archive','factor']:
        e=Engine(tag);frames.append(inspect(e));del e;gc.collect()
    df=pd.concat(frames);write(df,'opportunities')
    v=df.drop_duplicates(['tag','sym','period','d0']).copy()
    v['hold']=pd.cut(v.daysStrong,[-1,2,6,10])
    v['heatband']=pd.cut(v.heat,[-100,.65,1,100])
    v['length']=pd.cut(v.age,[0,1,4,10,25])
    v['speed']=pd.cut(v.close20,[-10,.03,.08,.15,10])
    v['stage']=np.select([v.age==1,v.shrink],['next','shrink'],'other')
    tab=[]
    for scope,ds in [('core',v[v.family=='first']),('60',v[v.period==60]),('all',v)]:
        for feat in ['family','score','hold','heatband','length','stage','dry','speed']:
            p=ds.groupby(['tag','bull',feat],observed=True).agg(n=('sym','size'),hit1=('hit1','mean'),hit3=('hit3','mean'),quick=('quick','mean'),still=('still','mean'),alive=('alive','mean'),ret20=('ret20','mean')).reset_index()
            tab.append(p.rename(columns={feat:'bin'}).assign(feature=feat,scope=scope))
    g=pd.concat(tab);write(g,'groups')
    print(g.query("scope=='60' and tag=='archive' and feature!='dry'").round(3).to_string(index=False))
    protected()
