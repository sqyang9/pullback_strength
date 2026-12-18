from evaluate6 import *
from extra6 import extras
import gc
variants={k:tests[k] for k in ['cash4','cash8','weak','compare','wait','short','hold','half','fill']}
variants.update(plain=config('trail','mix'),soft=config('trail','soft'),patient=config('patient','soft'),
    pure=config('patient','mix'),small=config('trail','soft',3),larger=config('trail','soft',5),
    two=config('trail','soft',delay=2),ten=config('trail','soft',delay=10),
    mild=config('trail','soft',unit=2000),wide=config('trail','soft',unit=4000),
    supplement=extras['swing3_4_2_0.5'])
focus=['cash4','weak','compare','plain','soft','patient','pure','supplement']
def verify():
    out=[];tail=[];stress=[]
    for tag in ['archive','factor']:
        eng=Test(tag)
        if tag=='archive':
            main=batch(eng,variants,label='final')
            show(main)
            for name in focus:
                kw=variants[name]
                a,b,l,z=eng.walk(**kw)
                top=a.nlargest(3,'pnl')
                for label,ex in [('top3',set(top.buy)),('year25',set(t for t,_ in eng.byday if t.startswith('2025')))]:
                    h=eng.walk(**kw,skip=ex)
                    stress.append(dict(label=name,exclude=label,**stats(*h)))
        else:
            for name in focus:
                a=eng.walk(start='2024-01-01',end='2026-12-11',**variants[name])[0]
                g=a[a.buy>END]
                tail.append(dict(label=name,n=len(g),opened=sum(g.reason=='open'),pnl=g.pnl.sum()))
        for agree in [False,True]:
            configs={name:dict(variants[name],agree=agree) for name in focus}
            t=batch(eng,configs,start='2024-01-01',details=False,label=tag+('_common' if agree else '_same'))
            out.append(t.assign(agree=agree))
        eng.simulate.cache_clear();eng.price.cache_clear()
        del eng;gc.collect()
    cross=pd.concat(out)
    write(cross,'cross');write(tail,'tail');write(stress,'skip')
    matched=cross[cross.when=='now'].pivot_table(index='label',columns=['agree','tag'],values=['net','ex25'])
    print(matched.round().to_string());print(pd.DataFrame(tail).round())
    results=[]
    for name in focus:
        s=main[(main.label==name)&(main.when=='now')].iloc[0]
        delayed=main[(main.label==name)&(main.when=='late')].net.iloc[0]
        y=cross[(cross.label==name)&(cross.when=='now')&~cross.agree]
        results.append(dict(label=name,freq=s['median']>=8,win=s.win>=.55,months=s.ratio>=.6,stale=s.stale<=120,ex3=s.ex3>0,late=delayed>0,both=min(y.ex25)>0))
    write(results,'goals')
    protected()
if __name__=='__main__':verify()
