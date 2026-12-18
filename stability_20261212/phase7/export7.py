from audit7 import *
from market6 import load
import json
def read(f):return pd.read_csv(D/(f+'.csv'),dtype={'sym':str,'old':str,'new':str}).fillna('')
def generate():
    a,l,z,b=[pd.concat([read('study_'+s),read('decision_'+s),read('locked_'+s)]) for s in ['trades','sales','nav','lines']]
    order=['frozen','change','dynamic','delayed','delayedSwitch','early','rotate','long','slow','active','two','runner','classic','switch','replace']
    out=[]
    e=Engine('archive','dip')
    legs={k:g for k,g in l.groupby(['label','sym','buy'])}
    lines={k:g for k,g in b.groupby(['label','sym','buy'])}
    for label in order:
        for r in a[a.label==label].sort_values('buy').itertuples():
            code=label,r.sym,r.buy
            x,h,ma,avg=e.data[r.sym];j=np.searchsorted(x[0],nday(r.buy));end=np.searchsorted(x[0],nday(r.sold or END))
            scale=x[6,j]/x[4,j]
            bars=[];acts=[[r.buy,'买入',r.qty,round(r.entry,3),r.qty]]
            if code in legs:
                for s in legs[code].itertuples():
                    acts.append([s.day,dict(first='首卖',trail2='跟踪减仓',protect='保护退出',switch='换出',time='到期',delayed='顺延退出',fade='转弱退出')[s.reason],s.qty,round(s.price,3),s.left])
            rules={}
            if code in lines:
                for t in lines[code].itertuples():rules[t.day]=(round(t.trail,3) if t.qty>100 else None,round(t.stop,3))
            start=max(j-14,0);stop=min(len(h),end+15,np.searchsorted(x[0],nday(END),side='right'))
            for k in range(start,stop):
                day=date(x[0,k])
                if day not in e.idays:continue
                tr,st=rules.get(date(x[0,k-1]),(None,None))
                bars.append([day,*[round(float(i*scale),3) for i in x[1:5,k]],int(e.green[e.idays[day]]),int(e.feat[r.sym][1][k-1]),tr,st])
            out.append(dict(group=label,sym=r.sym,date=r.buy,pnl=round(r.pnl),kind=r.kind,events=acts,bars=bars,price=round(r.stop,2),opened=not bool(r.sold)))
    html=(D/'template.html').read_text(encoding='utf8')
    (D/'趋势复盘.html').write_text(html.replace('PAYLOAD',json.dumps(out,ensure_ascii=False,allow_nan=False,separators=(',',':'))),encoding='utf8')
    print(len(out))
if __name__=='__main__':generate()
