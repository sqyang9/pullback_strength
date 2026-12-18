from review9 import *
from diagnose9 import read
def run():
    rows=[]
    for tag in ['archive','factor']:
        e=Engine(tag)
        signals=e.all_days
        for name,lo,hi in [('single','2024-09-30','2024-09-30'),('period','2024-09-24','2024-10-10')]:
            e.all_days={day:[item for item in items if not lo<=item[0].d0<=hi] for day,items in signals.items()}
            for start in ([START,'2024-01-01'] if tag=='archive' else ['2024-01-01']):
                for label in ['original','fixed','early','contract','watch']:
                    u=e.walk(start=start,clock='mixed',env='dryRed',**variants[label]);audit(u)
                    rows.append(dict(tag=tag,start=start,label=label,exclude=name,**metrics(u)))
        del e;gc.collect()
    write(rows,'skip_cluster')
    print(pd.DataFrame(rows).query("start=='2023-01-01' or tag=='factor'")['tag exclude label n closed_win months net ex25 ex3 stale'.split()].round(2).to_string(index=False))
    data=[]
    for tag in ['archive','factor']:
        v=read('unique')
        v=v[(v.tag==tag)&v.bull&(v.d0!='2024-09-30')]
        for label,k in [('all',v),('early',v[v.stage=='early']),('triple',v[v.votes==3]),('contract',v[v.pull==1])]:
            for name,t in [('3to8',k[k.dist.between(.03,.08,inclusive='right')]),('above8',k[k.dist>.08]),('below3',k[k.dist<=.03])]:
                data.append(dict(tag=tag,label=label,zone=name,n=len(t),fast=t.fast.mean(),hit1=t.hit1.mean(),hit3=t.hit3.mean()))
    write(data,'position')
    print(pd.DataFrame(data).query("label=='contract' or label=='triple'").round(3).to_string(index=False))
    protected()
if __name__=='__main__':run()
