from review8 import *
if __name__=='__main__':
    rows=[];tr=[]
    for tag in ['archive','factor']:
        e=Engine(tag)
        for start in ([START,'2024-01-01'] if tag=='archive' else ['2024-01-01']):
            for mode in ('guard','legacy'):
                for end in (END,e.cal[-1]):
                    for when in (['normal','late'] if end==END else ['normal']):
                        out=e.walk(start=start,end=end,when=when,riskmode=mode,groups=B,rule='spare',rank='core',**book()['reserve'])
                        audit(out)
                        a=out[0];new=a[a.family!='first']
                        meta=dict(tag=tag,start=start,end=end,clock=when,mode=mode)
                        rows.append(dict(**meta,added=len(new),added_net=new.pnl.sum(),**metrics(out)))
                        tr.append(a.assign(**meta))
        del e;gc.collect()
    write(rows,'spare');write(pd.concat(tr),'spare_trades')
    print(pd.DataFrame(rows).query("mode=='guard' or (clock=='normal' and end=='2026-07-31')")['tag start end clock mode n median added added_net closed_win months net dd ex3 ex25 stale'.split()].round(2).to_string(index=False))
    protected()
