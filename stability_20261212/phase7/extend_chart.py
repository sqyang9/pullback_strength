from freeze7 import *
if __name__=='__main__':
    nav=[];mm=[];trades=[]
    for tag,start in [('archive',START),('factor','2024-01-01')]:
        e=Engine(tag,'dip')
        out=e.walk7(start=start,end=e.cal[-1],when='greenPM',**params)
        a,l,z,r,b=out
        m=audit(out,tag)
        nav.append(z.assign(label=tag));mm.append(m);trades.append(a.assign(label=tag))
        original=pd.read_csv(D/'locked.csv')
        check=original[(original.label=='frozen')&(original.tag==tag)&(original.start==start)&(original.end==e.cal[-1])&(original.when=='greenPM')].iloc[0]
        assert abs(z.change.sum()-check.net)<1e-5 and len(a)==check.n
        print(tag,m.tail(6).to_string(index=False),m.groupby(m.day.str[:4]).sum(numeric_only=True).to_string())
        e.price.cache_clear();del e;gc.collect()
    write(pd.concat(nav),'extend_nav');write(pd.concat(mm),'extend_months');write(pd.concat(trades),'extend_trades')
    protected()
