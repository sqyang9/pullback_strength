from audit7 import *
plans7={k:cases[k] for k in ('slow','active','runner','two','replace')}
plans7.update(three=profile()['3_0.1'],bounce=profile()['bounce_0.1'],cap=profile()['cap_0.1'],deep=profile()['deep_0.1'],rotate=dict(test['active'],switch='strict'))
if __name__=='__main__':
    results=[]
    for tag in ['archive','factor']:
        e=Engine(tag,'dip')
        for start in ([START,'2024-01-01'] if tag=='archive' else ['2024-01-01']):
            out=batch(e,plans7,'sim'+tag+start[:4],times=['greenPM','green14','lag','doubled'],details=False,start=start)
            results.append(out.assign(start=start))
            if start==START:print(out[out.when.isin(['greenPM','green14'])]['label when n median closed_win months net ex3 stale 2026 supp_net'.split()].round(3).to_string(index=False),flush=True)
        e.price.cache_clear();del e;gc.collect()
    write(pd.concat(results),'sessions')
