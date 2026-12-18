from evaluate6 import *
options={f'{mode}_{rank}_{cap}_{src}':config(mode,rank,cap,source=src)
         for mode in ('trail','fade','recycle') for rank in ('mix','soft') for cap in (4,5) for src in ('base','idle','fill')}
if __name__=='__main__':
    e=Test()
    t=batch(e,options,label='options',details=False)
    v=t.query("when=='now'").set_index('label')
    v['late']=t.query("when=='late'").set_index('label').net
    v['slip']=t.query("when=='slip'").set_index('label').net
    print(v['n median win months net ex3 ex25 dd stale late slip 2026'.split()].round(2).to_string())
