from audit7 import *
if __name__=='__main__':
    frames=[]
    for tag in ['archive','factor']:
        e=Engine(tag,'dip')
        for start in ([START,'2024-01-01'] if tag=='archive' else ['2024-01-01']):
            f=batch(e,{n:cases[n] for n in ('slow','active','runner','two')},tag+'timing'+start[:4],times=['greenPM','redPM','pm','pmCost','last'],details=False,start=start)
            frames.append(f.assign(start=start))
        e.price.cache_clear();del e;gc.collect()
    t=pd.concat(frames);write(t,'timing')
    print(t[t.start==START]['label when n median closed_win months net ex3 ex25 dd stale supp_net'.split()].round(2).to_string(index=False))
    print(t[t.start!=START].pivot_table(index=['label','when'],columns='tag',values=['ex25','net']).round().to_string())
