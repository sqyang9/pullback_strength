from build8 import *
def read(s):return pd.read_csv(D/(s+'.csv'),dtype={'sym':str})
def main():
    a=read('trades');s=read('review')
    a=a[(a.end=='2026-07-31')]
    m=a[a['mode']=='equal']
    groups=[];pairs=[];counts=[]
    for (tag,start,name),v in m.groupby(['tag','start','label']):
        meta=dict(tag=tag,start=start,label=name)
        rr=v.R.to_numpy()
        for scheme in ('tier','stage','demand'):
            if scheme=='tier':w=np.select([v.score<=1,v.score==4],[.5,1.5],1.)
            if scheme=='stage':w=np.select([~v.bull|(v.score<2)|(v.distance>.08),(v.score>=3)&v.distance.between(.03,.08,inclusive='right')],[.5,1.5],1.)
            if scheme=='demand':w=np.where(v.bull,1.5,.5)
            w=w/w.mean()
            delta=rr*(w-1)
            # Paired monthly block resampling. Maintain the observed normalized weights.
            months=pd.period_range(start,'2026-07',freq='M').astype(str)
            blocks=pd.Series(delta,index=v.buy.str[:7]).groupby(level=0).sum().reindex(months,fill_value=0).values
            n=len(blocks)
            idx=(np.random.default_rng(81).integers(0,n,(5000,(n+2)//3,1))+np.arange(3))%n
            lo,hi=np.quantile(blocks[idx.reshape(5000,-1)[:,:n]].sum(axis=1),[.025,.975])
            pairs.append(dict(**meta,method=scheme,n=len(v),base=rr.sum(),resized=(rr*w).sum(),diff=delta.sum(),low=lo,high=hi,without3=delta[rr.argsort()[:-3]].sum()))
        vh=v.assign(grade=pd.cut(v.score,[-1,1,3,4],labels=['weak','mid','strong']))
        for (bull,grade),g in vh.groupby(['bull','grade'],observed=True):
            groups.append(dict(**meta,bull=bull,grade=grade,n=len(g),R=g.R.mean(),med=g.R.median(),win=(g.pnl>0).mean(),net=g.pnl.sum(),total=g.initial_risk.sum()))
    write(pairs,'same_entries');write(groups,'grade')
    keys=['sym','buy']
    for (tag,start,mode),t in a.groupby(['tag','start','mode']):
        base=t[t.label=='core'].set_index(keys)
        for lab in ['reserve','shrink','firstAll']:
            v=t[t.label==lab].set_index(keys)
            both=base.index.intersection(v.index);miss=base.drop(both);new=v.drop(both)
            counts.append(dict(tag=tag,start=start,mode=mode,label=lab,common=len(both),shared=v.loc[both].pnl.sum()-base.loc[both].pnl.sum(),
              missing=len(miss),missed_net=miss.pnl.sum(),extra=len(new),new_net=new.pnl.sum(),total=v.pnl.sum()-base.pnl.sum()))
    write(counts,'change')
    frames=[]
    for (tag,start,lab,mode),v in a.groupby(['tag','start','label','mode']):
        for y,g in v.groupby(v.buy.str[:4]):
            frames.append(dict(tag=tag,start=start,label=lab,mode=mode,year=y,n=len(g),net=g.pnl.sum(),wins=(g.pnl>0).mean(),green=g[g.bull].pnl.sum(),red=g[~g.bull].pnl.sum()))
    write(frames,'annual')
    t=pd.DataFrame(pairs)
    print(t[t.label.isin(['core','reserve'])].round(2).to_string(index=False))
    print(pd.DataFrame(counts).query("label=='reserve' and mode=='guard'").round(1).to_string(index=False))
    print(pd.DataFrame(frames).query("label=='reserve' and mode=='guard' and (tag=='factor' or start=='2023-01-01')").round(2).to_string(index=False))
    v=s[(s.label=='reserve')&(s['mode']=='guard')]
    print(v['tag start end clock n median months closed_win above8 risk net ex3 ex25 dd stale streak'.split()].round(3).to_string(index=False))
    print(s[(s.label=='reserve')&(s.start=='2023-01-01')&(s.end=='2026-07-31')&(s.clock=='normal')]['mode risk n net dd stale ex3 months above8'.split()].round(2))
if __name__=='__main__':main()
