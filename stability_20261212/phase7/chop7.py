from freeze7 import *
if __name__=='__main__':
    rows=[];diagnosis=[]
    for tag,start in [('archive',START),('factor','2024-01-01')]:
        e=Engine(tag,'dip')
        raw=e.days
        def state(d):
            j=e.idays[d]
            flip=np.count_nonzero(np.diff(e.green[max(0,j-4):j+1]))>=2
            return ('chop_' if flip else 'calm_')+('green' if e.green[j] else 'red')
        def allow(q):
            if q.kind!='base' or e.green[e.idays[q.buy]]:return True
            if state(q.buy)!='chop_red':return False
            score,up,strong,heat=e.state(q.sym,e.market[q.Index][0])
            return strong and heat<1
        alt={d:[q for q in qs if allow(q)] for d,qs in raw.items()}
        for end in (END,e.cal[-1]):
            for when in ('greenPM','lag'):
                for name,src,cfg in [('frozen',raw,params),('chop',alt,dict(params,filt='all'))]:
                    e.days=src
                    out=e.walk7(start=start,end=end,when=when,**cfg)
                    a=out[0]
                    new=a[(a.kind=='base')&(a.buy.map(state)=='chop_red')]
                    audit(out,name)
                    rows.append(dict(tag=tag,when=when,end=end,label=name,new=len(new),contribution=new.pnl.sum(),**metrics(out)))
                    if name=='frozen' and when=='greenPM' and end!=END:
                        v=a.assign(state=a.buy.map(state),period=np.where(a.buy>'2026-01-30','stalled','earlier'))
                        for (seg,st),g in v.groupby(['period','state']):
                            diagnosis.append(dict(tag=tag,period=seg,state=st,n=len(g),wins=(g.pnl>0).sum(),net=g.pnl.sum(),risk=g.initial_risk.sum()))
        e.price.cache_clear();del e;gc.collect()
    write(rows,'chop_tests');write(diagnosis,'chop_groups')
    print(pd.DataFrame(rows)['tag end when label new contribution n median net ex3 stale'.split()].round(1).to_string(index=False))
    print(pd.DataFrame(diagnosis).round(1).to_string(index=False))
    protected()
