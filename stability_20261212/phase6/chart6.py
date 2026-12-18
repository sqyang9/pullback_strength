from audit6 import *
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.patches import Rectangle
ink='#132E43';gray='#516879';grid='#DCE6EF';blue='#4058AC';teal='#08796D';brick='#B2482B';gold='#AC6405'
plt.rcParams.update({'font.family':'Microsoft YaHei','text.color':ink,'axes.unicode_minus':False,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.spines.bottom':False,'xtick.color':gray,'ytick.color':gray})
def txt(x,y,s,sz=10,c=ink,b=False,ha='left'):
    fig.text(x,y,s,fontsize=sz,ha=ha,va='center',color=c,weight='bold' if b else 'normal')
def clean(ax):
    ax.set_axisbelow(True);ax.grid(axis='y',color=grid,lw=.6);ax.tick_params(length=0,pad=5,labelsize=9)
def rect(x,y,w,h,col):
    fig.add_artist(Rectangle((x,y),w,h,facecolor=col,edgecolor='none',zorder=0))
a=read('final_trades').query("label=='patient'");l=read('final_sales').query("label=='patient'")
st=read('stub').query("label=='patient' and stage=='second'")
fig=plt.figure(figsize=(12.5,7.7),dpi=135,facecolor='white')
txt(.045,.945,'等持仓自身转弱再卖，最后 100 股能多赚多少？',19,ink,1)
txt(.045,.891,'30 万元模拟账户    /    最多 4 只，底仓占位    /    日线按买入日价格折算    /    选取二次兑现后留仓收益最高与最低的两例',10.5,gray)
for i,s in enumerate(['603083','600161']):
    u=.045+.48*i;r=a[a.sym==s].iloc[0];g=l[l.sym==s];tail=st[st.sym==s].iloc[0]
    assert abs(tail.impact-(st.impact.max() if i==0 else st.impact.min()))<.01
    txt(u,.817,s+'    '+r.buy+'  至  '+r.sold,12,ink,1)
    txt(u,.766,f'留 100 股比当时清仓 {tail.impact:+,.0f} 元',13,teal if i==0 else brick,1)
    x=load('archive',s);d=x[0];k=np.searchsorted(d,nday(r.buy));q=np.searchsorted(d,nday(r.sold))
    scale=x[6,k]/x[4,k]
    o,h,lo,c=x[1:5]*scale;ma=pd.Series(c).rolling(10).mean().to_numpy()
    j=np.arange(k-5,q+3);ax=fig.add_axes([u+.033,.438,.397,.275]);clean(ax)
    start=np.searchsorted(d,nday(r.second))
    ax.axvspan(start,q,color='#E3F3F0',zorder=0)
    for t in j:
        col='#D15B48' if c[t]>=o[t] else '#238779'
        ax.vlines(t,lo[t],h[t],color=col,lw=.8)
        ax.add_patch(Rectangle((t-.34,min(o[t],c[t])),.68,max(.01,abs(o[t]-c[t])),facecolor=col))
    ax.plot(j,ma[j],color=gold,lw=1.2)
    ax.axhline(r.stop,color=gray,ls='--',lw=.9)
    events=[(r.buy,r.entry,r.qty,r.qty)]+[(v.day,v.price,v.qty,v.left) for v in g.itertuples()]
    for z,((dt,px,n,left),color,mk) in enumerate(zip(events,[blue,ink,gold,brick],['^','o','D','v'])):
        t=np.searchsorted(d,nday(dt))
        ax.scatter(t,px,s=56,color=color,edgecolors='white',lw=.6,zorder=6,marker=mk)
        y=.311-z*.045
        txt(u,y,['▲  买入','●  首卖','◆  再卖','▼  退出'][z],10,color,True)
        for dx,val in [(.16,dt[5:]),(.25,f'{px:.2f}'),(.34,f'{n:,}'),(.428,f'{left:,}')]:
            txt(u+dx,y,val,10,ink,False,'right')
    ticks=np.linspace(j[0],j[-1],5).astype(int);ax.set_xticks(ticks,[date(d[t])[5:] for t in ticks])
    for dx,val in [(0,'动作'),(.16,'日期'),(.25,'模拟价'),(.34,'成交股数'),(.428,'剩余股数')]:
        txt(u+dx,.36,val,9.4,gray,False,'right' if dx else 'left')
    rect(u,.336,.43,.0015,grid)
txt(.045,.104,'棕线为 10 日均线，灰虚线为初始止损，浅绿色区间为仅剩 100 股的持有期。金额按同笔第二次卖出时全部清仓计算差额。',9.7,gray)
txt(.045,.052,'28 笔二次兑现后留底仓，9 笔多赚，合计多赚 799 元。去掉左侧这一笔，合计少赚 523 元。',11,ink,1)
fig.savefig(D/'底仓案例.png');plt.close(fig)
fig=plt.figure(figsize=(12.5,6.6),dpi=130,facecolor='white')
txt(.05,.942,'减少同时持股后，账户表现和成交频率如何变化',18,ink,1)
txt(.05,.882,'2023 年 1 月至 2026 年 7 月    /    初始资金 30 万元    /    每日按收盘估值，扣除模拟费用与滑点',10,gray)
z=read('final_equity');f=read('final');v=f[f.when=='now'].set_index('label')
xs=[.05,.285,.39,.506,.62,.735,.847,.95]
for j,name in enumerate(['方案','交易笔数','胜率','净收益','去前三笔','晚一小时','最大回撤','停滞天数']):
    txt(xs[j],.805,name,9.6,gray,False,'right' if j else 'left')
ax=fig.add_axes([.085,.155,.856,.354]);clean(ax)
for i,(keyname,label,col) in enumerate([('cash8','原兑现 · 8 只',gray),('cash4','原兑现 · 4 只','#975628'),('pure','转弱再卖 · 4 只',blue),('patient','转弱再卖并比强弱 · 4 只',teal)]):
    g=z[z.label==keyname];r=v.loc[keyname];late=f[(f.label==keyname)&(f.when=='late')].net.iloc[0]
    for j,val in enumerate([label,str(r.n),f'{r.win:.1%}',f'{r.net/1e4:+.2f}',f'{r.ex3/1e4:+.2f}',f'{late/1e4:+.2f}',f'{r.dd/1e4:.2f}',str(r.stale)]):
        txt(xs[j],.75-i*.049,val,10.2,col,True,'right' if j else 'left')
    ax.plot(np.arange(len(g)),(g.nav-CASH)/1e4,color=col,lw=1.65 if i==3 else 1.2)
txt(.05,.55,'累计净收益  /  万元',11,ink,1)
labels=pd.Series(g.day.values).str[:7]
ticks=[i for i in range(len(labels)) if labels[i][-2:] in ('01','07') and (i==0 or labels[i-1]!=labels[i])]
ax.set_xticks(ticks,[labels[i] for i in ticks]);ax.set_xlim(0,len(labels));ax.axhline(0,color=gray,lw=.6)
txt(.05,.055,'金额均为万元。停滞天数按未创新高的交易日计算。新信号弱于最弱持仓时减半新单风险，所有老仓仅按各自的退出条件卖出。',9.7,gray)
fig.savefig(D/'账户比较.png');plt.close(fig)
