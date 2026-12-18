from decision7 import *
if __name__=='__main__':
    out=[]
    for tag in ['archive','factor']:
        e=Engine(tag,'dip')
        for start in ([START,'2024-01-01'] if tag=='archive' else ['2024-01-01']):
            for label in ['delayed','early']:
                u=e.walk7(start=start,when=('next' if label=='delayed' else 'lag'),**final[label])
                audit(u,label)
                out.append(dict(tag=tag,start=start,label=label,**metrics(u)))
        e.price.cache_clear();del e;gc.collect()
    write(out,'one_hour_later')
    print(pd.DataFrame(out)['label start tag n median closed_win months net ex3 ex25 dd stale'.split()].round(2).to_string())
    protected()
