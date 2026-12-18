from decision7 import *
def samples():
    return {f'{style}_{slots}':dict(plans7[slots],style=style) for style in ('shock','support','smallRange','recover','normal','baseline') for slots in ('active','bounce')}
if __name__=='__main__':
    out=[]
    for tag in ['archive','factor']:
        e=Engine(tag,'dip')
        for start in ([START,'2024-01-01'] if tag=='archive' else ['2024-01-01']):
            for k,v in samples().items():
                a,l,z,r,b=e.walk7(when='greenPM',start=start,**v)
                out.append(dict(tag=tag,start=start,label=k,**metrics((a,l,z,r,b))))
        e.price.cache_clear();del e;gc.collect()
    x=pd.DataFrame(out);write(x,'quality')
    print(x[x.start==START]['label n median closed_win months net ex3 supp_net stale'.split()].round(3).to_string(index=False))
    print(x[x.start!=START].pivot_table(index='label',columns='tag',values=['net','supp_net','ex25']).round().to_string())
