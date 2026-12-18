from portfolio import *
def extra():
    out={}
    for (tag,sym),g in F.groupby(['source','sym']):
        x,h,ok,match=load5(tag,sym)
        for q in g.itertuples():
            for time in TIMES[:-1]:
                entry=quote(q,h,time)
                for mode in ['trim','trim2','trim6']:
                    j=q.Index
                    v=path(x,h,q,entry,mode) if entry else None
                    if v:
                        old=paths[j,time,'H']
                        assert v['sell']==old['sell'] and v['part']==old['part']
                    out[j,time,mode]=v
            for mode in ['trim','trim2','trim6']:
                out[q.Index,'split',mode]=blend(out[q.Index,'now',mode],out[q.Index,'late',mode])
    with open(D/'extra.pkl','wb') as stream:pickle.dump(out,stream,protocol=5)
def extend():
    with open(D/'extra.pkl','rb') as stream:paths.update(pickle.load(stream))
if __name__=='__main__':extra()
