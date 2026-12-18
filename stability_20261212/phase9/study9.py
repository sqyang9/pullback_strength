from engine9 import *
def events(e):
    ans=[]
    for day,qs in e.all_days.items():
        if day>END:continue
        for q,f,st in qs:
            j=e.market[q.Index][0]
            x,h,ma,m10=e.data[q.sym]
            if j+20>=len(ma) or x[0,j+20]>nday(END):continue
            op=h[j,2,0];ep=op*1.001
            if not (np.isfinite(h[j,:,2]).all() and h[j,:2,2].min()>=q.pivot and ac.inside(ep,q.pivot,q.ceiling) and ac.inside(op,q.pivot,q.ceiling)):continue
            lows=np.r_[h[j,2:,2].min(),x[3,j+1:j+21]]
            stops=np.flatnonzero(lows<q.pivot)
            n=int(stops[0]) if len(stops) else 21
            target=(max(x[2,j+1:j+n],default=ep)-ep)/(ep-q.pivot)
            ans.append(dict(**q._asdict(),tag=e.tag,bull=e.green[e.idays[day]],family=f,entry=ep,dist=x[4,j-1]/ma[j-1]-1,fast=n<=2,hit1=target>=1,hit3=target>=3,net20=x[4,j+20]/ep-1,stay=e.feat[q.sym][2][j:j+5].mean()))
    return pd.DataFrame(ans)
def report(a):
    key=['tag','sym','d0']
    a=a.sort_values(['buy','bar','sym'])
    base=a.drop_duplicates(key).copy()
    base['independent']=base.levels>=2
    base['ageBand']=pd.cut(base.age,[0,4,10,25]).astype(str)
    base['shape']=np.select([base.progressive==1,base.pull==1],['progressive','simple'],'none')
    base['pressure']=np.select([base.down2<1,base.down2>=1],['lighter','heavier'],'unknown')
    base['votes']=base.independent.astype(int)+base.pull+base.dry
    rows=[]
    def add(df,col,scope):
        for (tag,bull,group),g in df.groupby(['tag','bull',col],observed=True):
            rows.append(dict(tag=tag,bull=bull,scope=scope,feature=col,group=group,n=len(g),anchors=g.groupby(key).ngroups,hit1=g.hit1.mean(),fast=g.fast.mean(),hit3=g.hit3.mean(),stay=g.stay.mean(),ret20=g.net20.mean()))
    for col in ('stage','ageBand','shape','family','votes','dry'):add(base,col,'first')
    for col in ('independent','levels','nested'):add(base[base.complete==1],col,'first')
    for col in ('shape','pressure','progressive'):add(base[(base.age>=5)&(base.pull==1)],col,'contracted')
    for age,g in base[(base.age>=5)&(base.pull==1)].groupby('ageBand'):add(g,'progressive',age)
    repeat=a[a.distinct==1].drop_duplicates(key)
    add(repeat,'pull','newtest')
    add(a[a.initial==0].drop_duplicates(key),'pull','missed')
    matched=a[a.initial==1].merge(repeat,on=key,suffixes=('_first','_later'),validate='1:1')
    write(matched,'paired')
    for (tag,bull),g in matched.groupby(['tag','bull_first']):
        for side in ['first','later']:
            rows.append(dict(tag=tag,bull=bull,scope='paired',feature='visit',group=side,n=len(g),anchors=len(g),**{col:g[col+'_'+side].mean() for col in ('hit1','hit3','fast','stay','net20')}))
    v=pd.DataFrame(rows)
    write(v,'groups');write(a,'events');write(base,'unique')
    print(v[(v.tag=='archive')&v.bull&(~v.feature.isin(['ageBand','family']))]['scope feature group n hit1 fast hit3'.split()].round(3).to_string(index=False))
    print('pairs',len(matched),len(base),len(a))
if __name__=='__main__':
    frames=[]
    for tag in ('archive','factor'):
        e=Engine(tag);frames.append(events(e));del e;gc.collect()
    report(pd.concat(frames))
    protected()
