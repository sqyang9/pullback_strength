from review8 import *
def run():
    rows=[];trades=[];nav=[];led=[];check=[]
    for tag in ['archive','factor']:
        e=Engine(tag)
        for start in ([START,'2024-01-01'] if tag=='archive' else ['2024-01-01']):
            for rm in ('market','blend'):
                for end in (END,e.cal[-1]):
                    for when in (['normal','late','cost'] if end==END else ['normal']):
                        out=e.walk(start=start,end=end,when=when,riskmode=rm,**book()['reserve'])
                        audit(out);a,l,z,r,b=out
                        meta=dict(tag=tag,start=start,end=end,clock=when,mode=rm,label='reserve')
                        rows.append(dict(**meta,risk=a.initial_risk.sum(),green=a[a.bull].pnl.sum(),red=a[~a.bull].pnl.sum(),**metrics(out)))
                        if when=='normal':
                            trades.append(a.assign(**meta));nav.append(z.assign(**meta));led.append(l.assign(**meta))
                            if end==END:
                                for kind,drop in [('skip2025',set(d for d in e.cal if d.startswith('2025'))),('top3days',set(a.nlargest(3,'pnl').buy))]:
                                    alt=e.walk(start=start,end=end,when=when,riskmode=rm,skip=drop,**book()['reserve'])
                                    check.append(dict(**meta,test=kind,**metrics(alt)))
        del e;gc.collect()
    write(rows,'sizing');write(check,'omit')
    for name,arr in [('size_trades',trades),('size_nav',nav),('size_sales',led)]:write(pd.concat(arr),name)
    print(pd.DataFrame(rows)['tag start end clock mode n median closed_win months net ex3 ex25 dd stale'.split()].round(2).to_string(index=False))
    protected()
if __name__=='__main__':run()
