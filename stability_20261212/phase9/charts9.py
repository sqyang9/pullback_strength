from diagnose9 import *
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.patches import Rectangle
import json
ink='#152F45';gray='#526D7E';blue='#2E5BA7';green='#11825E';red='#BD5448';och='#AE6512';purple='#7F4C9A'
plt.rcParams.update({'font.family':'Microsoft YaHei','axes.unicode_minus':False,'text.color':ink,'axes.spines.top':False,'axes.spines.bottom':False,'axes.spines.left':False,'axes.spines.right':False,'xtick.color':gray,'ytick.color':gray})
def tx(x,y,t,s=10,c=ink,b=0):
    fig.text(x,y,t,va='center',fontsize=s,color=c,weight='bold' if b else 'normal')
def bars(ax):
    ax.tick_params(length=0,labelsize=9)
    ax.set_axisbelow(True);ax.grid(axis='y',color='#D7E4EC',lw=.6)
def case(r):
    x=load(r.tag,r.sym);d,o,h,l,c,v,raw=x
    a=np.searchsorted(d,nday(r.d0));j=np.searchsorted(d,nday(r.buy));i=np.searchsorted(d,nday(r.firstday))
    left=a-13;right=j+21
    unit=raw[j]/c[j]
    ma=pd.Series(c).rolling(20).mean().to_numpy();m=pd.Series(c).rolling(10).mean().to_numpy()
    data=[[date(d[k]),*[round(t*unit,3) for t in x[1:5,k]],round(100*v[k]/max(v[a],1),2),round(ma[k]*unit,3),int(c[k-1]>m[k-1]>m[k-4])] for k in range(left,right)]
    return dict(sym=r.sym,date=r.buy,d0=r.d0,a=int(a-left),j=int(j-left),i=int(i-left),market=bool(r.bull),first=r.firstday,ft=int(r.firstslot),t=int(r.bar),
        bars=data,entry=round(r.entry*unit,4),pivot=round(r.pivot*unit,4),hits=[bool(r.hit1),bool(r.hit3),bool(r.fast)],turn=int(r.turns),
        stage=r.stage,levels=int(r.levels),nested=int(r.nested),pull=int(r.pull),seq=int(r.progressive),dry=int(r.dry),dist=round(r.dist*100,1),
        vr=round(100*r.volratio) if pd.notna(r.volratio) else None,ar=round(100*r.contraction) if pd.notna(r.contraction) else None,
        ratio=[round(x*100) if pd.notna(x) else None for x in [r.vr2,r.ar2]],kind='再回踩' if r.distinct else '再确认' if not r.initial else '首确认',
        highs=[round(x*unit,3) if pd.notna(x) else None for x in [r.recent_high,r.mid_high,r.far_high]])
def cases():
    global fig
    ev=read('events').query("tag=='archive'").sort_values(['buy','sym'])
    samples=[case(r) for r in ev.itertuples()]
    print(len(samples))
    (D/'回踩观察.html').write_text((D/'template.html').read_text(encoding='utf8').replace('PAYLOAD',json.dumps(samples,ensure_ascii=False,allow_nan=False,separators=(',',':'))),encoding='utf8')
    fig=plt.figure(figsize=(12.8,7.5),dpi=125)
    tx(.04,.946,'同日突破、同样三项确认，再回踩的结果仍然不同',18,ink,1)
    tx(.04,.883,'2024 年 9 月 30 日突破   /   绿市 · 趋势初期   /   量价收缩、两段前高重合、转强前一根小时线收缩   /   历史信号示例',10.5,gray)
    for col,(code,subtitle) in enumerate([('300444','先到 3R'),('601966','两日后跌破前高')]):
        r=next(v for v in samples if v['sym']==code and v['d0']=='2024-09-30' and v['kind']=='再回踩')
        print(code,r['entry'],r['pivot'],r['hits'],r['ratio'],r['highs'])
        x=.066+.478*col
        tx(x,.807,code+'    '+subtitle,13,red if col else green,1)
        tx(x,.75,'首确认 '+r['first'][5:]+'    再回踩 '+r['date'][5:]+'    昨收高于 20 日线 '+str(r['dist'])+'%',9.7,gray)
        ax=fig.add_axes([x,.345,.41,.36]);bars(ax)
        vz=fig.add_axes([x,.198,.41,.115]);bars(vz)
        arr=r['bars'];n=len(arr);a=r['a'];i=r['i'];j=r['j'];p=r['pivot']
        for k,(day,o,h,l,c,v,ma,up) in enumerate(arr):
            ax.axvspan(k-.5,k+.5,fc='#E6F5ED' if up else '#FAE8E5',ec='none',zorder=-2)
            ax.vlines(k,l,h,color=ink,lw=.8)
            ax.add_patch(Rectangle((k-.31,min(o,c)),.62,max(.004,abs(c-o)),fc=ink if c>=o else 'white',ec=ink,lw=.7))
            vz.bar(k,v,.7,color=blue if k==a else och if k==i else purple if k==j else '#91AAB8')
        ax.hlines(p,-.5,n-.5,color=red,ls='--',lw=1.4)
        ax.plot([b[6] for b in arr],color=green,lw=1.35)
        for k,color in [(a,blue),(i,och),(j,purple)]:
            ax.axvline(k,color=color,ls=':',lw=1.4)
        ax.scatter([j],[r['entry']],color=purple,marker='^',s=70,edgecolor='white',zorder=8)
        ax.set_xlim(-.5,n-.5);vz.set_xlim(-.5,n-.5);ax.set_xticks([])
        ix=np.linspace(0,n-1,6).astype(int);vz.set_xticks(ix,[arr[k][0][5:] for k in ix]);vz.set_yticks([0,100],['0','100%'])
        tx(x,.126,'后半程相对前半程   ·   均量 '+str(r['ratio'][0])+'%     平均振幅 '+str(r['ratio'][1])+'%',10,ink,1)
    tx(.04,.055,'蓝线为突破日，橙线为首次确认，紫线为再回踩确认，三角为 13 点模拟价。红虚线为前高，绿线为 20 日线。量柱以突破日为 100%。',9.5,gray)
    fig.savefig(D/'再回踩案例.png');plt.close(fig)
def graph():
    global fig
    fig=plt.figure(figsize=(12,6.6),dpi=125)
    tx(.045,.931,'趋势初期的大涨优势，集中在少数同日突破的股票上',17.5,ink,1)
    tx(.045,.858,'主数据 · 市场偏强 · 每个 60 日前高锚点取首次可执行机会    /    2023 年 1 月至 2026 年 7 月',10.5,gray)
    tx(.045,.77,'■  全部事件',11,blue,1);tx(.23,.77,'■  剔除 2024 年 9 月 30 日突破的股票',11,och,1)
    t=read('clusters').query("tag=='archive'")
    for col,(what,key) in enumerate([('先达到 3R 的比例','hit3'),('入场至随后两日破位率','fast')]):
        x=.07+.48*col;tx(x,.678,what,12,ink,1)
        ax=fig.add_axes([x,.23,.398,.385]);bars(ax)
        for j,(test,color) in enumerate([('raw',blue),('omit',och)]):
            d=t[t.test==test].set_index('label').loc[['early','late','triple','other']]
            for k,val in enumerate(d[key].values*100):
                z=k+.37*(j-.5);ax.bar(z,val,.34,color=color)
                ax.text(z,val+1,f'{val:.1f}',color=color,fontsize=9,ha='center')
        ax.set_xticks(range(4),['趋势初期','成熟期','三项共振','未满三项']);ax.set_ylim(0,40)
        ax.set_yticks(range(0,41,10),[str(a)+'%' for a in range(0,41,10)])
    tx(.045,.123,'趋势初期 187 → 119 次，成熟期 142 → 141 次。三项共振 70 → 43 次，未满三项 459 → 407 次。两组分类会交叉。',10,gray)
    tx(.045,.059,'3R 指入场价上方三倍初始风险价差。次日起看 20 个交易日，破位当天按先破位处理。以上为信号统计，未计仓位限制。',9.6,gray)
    fig.savefig(D/'同日集中度.png');plt.close(fig)
if __name__=='__main__':cases();graph();protected()
