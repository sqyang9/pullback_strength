from audit6 import *
def test():
    allruns=[];broken=[]
    for tag in ['archive','factor']:
        e=Test(tag)
        for start in ([START,'2024-01-01'] if tag=='archive' else ['2024-01-01']):
            for active,cap in [(3,4),(3,5),(4,5),(4,4)]:
                for when in ['now','late','slip']:
                    out=e.walk(**dict(variants['patient'],cap=cap,active=active),when=when,start=start)
                    a,b,l,z=out
                    t=stats(*out)
                    assert (z.held-z.stub).max()<=active
                    allruns.append(dict(active=active,cap=cap,when=when,start=start,tag=tag,**t))
                    if tag=='archive' and start==START and active==cap==4 and when=='now':
                        assert abs(t['net']-57168.1842766)<.01
                        # Exclude old names sold in the first hour. No forward return used to pick the candidate.
                        pairs=read('pairs').query("label=='patient'").copy()
                        already={(r.day,r.sym) for r in l.itertuples() if r.left==0 and r.bar==0}
                        pairs=pairs.loc[[(r.date,r.old) not in already for r in pairs.itertuples()]].copy()
                        pairs['better']=pairs.lift>0
                        print(pairs.groupby('stronger').agg(n=('lift','size'),avg=('lift','mean'),median=('lift','median'),beat=('better','mean')))
                        write(pairs,'live_pairs')
                        g=read('stub').query("label=='patient'")
                        print('longer than 60',sum(g.total>60),g.total.max())
                        for name in ['patient','pure']:
                            w=read('final_trades').query('label==@name')
                            for s in w.itertuples():
                                x,h,ma,avg=e.data[s.sym];j=np.searchsorted(x[0],nday(s.buy))
                                if s.second:
                                    u=np.searchsorted(x[0],nday(s.second))
                                    first=np.searchsorted(x[0],nday(s.first))
                                    assert x[4,u-1]<avg[u-1] and u-first>=5
                                    assert np.nanmax(h[first:u,:,1])>=((s.entry+4*(s.entry-s.stop))*x[4,j]/x[6,j])-1.e-6
                                    broken.append(dict(label=name,sym=s.sym,buy=s.buy,first=s.first,second=s.second,prior_close=x[4,u-1],ma10=avg[u-1],gap=u-first))
        e.simulate.cache_clear();e.price.cache_clear();del e;gc.collect()
    t=pd.DataFrame(allruns);write(t,'caps');write(broken,'triggers')
    print(t[t.start==START]['active cap when n median net ex3 dd stale win months'.split()].round(2).to_string())
    print(t[(t.start!=START)&(t.when=='now')].pivot_table(index=['active','cap'],columns='tag',values=['ex25','net']).round().to_string())
    protected()
if __name__=='__main__':test()
