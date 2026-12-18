from replay import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
plt.rcParams.update({'font.family':'Microsoft YaHei','axes.unicode_minus':False})
ink='#112F46';mut='#50677C';teal='#006F68';rust='#AB422A';indigo='#3E5398';grid='#DBE4EA';gold='#A16005'
fig=plt.figure(figsize=(13.8,8.7),dpi=136,facecolor='white')
def msg(x,y,s,sz=11,c=ink,b=False):
    fig.text(x,y,s,fontsize=sz,color=c,weight='bold' if b else 'normal')
def candle(ax,bars,p):
    for j,(o,h,l,c) in enumerate(bars):
        co='#C96051' if c>=o else '#289580'
        ax.plot([j,j],[l,h],color=co,lw=1)
        ax.add_patch(Rectangle((j-.31,min(o,c)),.62,abs(c-o),edgecolor=co,facecolor=co,lw=1))
    ax.axhline(p,color=gold,ls='--',lw=1)
    ax.set_xlim(-.8,len(bars)-.2)
    ax.spines[:].set_visible(False)
    ax.tick_params(colors=mut,labelsize=9,length=0,pad=5)
    ax.set_axisbelow(True);ax.yaxis.grid(True,color=grid)
    ax.margins(y=.18)
def mark(ax,k,e,v,col):ax.scatter(k,e,s=130,marker=v,color=col,edgecolor='white',lw=1.15,zorder=8)
f=pd.read_csv(D/'morning_trades.csv',dtype={'sym':str})
msg(.045,.94,'同一个分批规则，如何改变两笔交易？',21,ink,True)
msg(.045,.889,'左图为 60 分钟买点，横轴用每根线的结束时间。右图为日线持仓过程。价格按入场日坐标显示，单位为元。',11,mut)
msg(.045,.845,'●  10:30 确认',11,teal,True);msg(.205,.845,'▲  下一小时开盘买入',11,indigo,True);msg(.426,.845,'◆  触及 1R 卖出三分之二',11,gold,True);msg(.682,.845,'▼  卖出余仓',11,ink,True);msg(.836,.845,'虚线为前高',11,gold)
for row,(symbol,name,buy,description) in enumerate([('600501','航天晨光','2023-03-17','分批后由亏转盈'),('603083','剑桥科技','2023-02-09','提前卖出压低大赢家收益')]):
    g=f[(f.source=='archive')&(f.sym==symbol)&(f.buy==buy)]
    q=g[g['style']=='H'].iloc[0];a=g[g['style']=='base'].iloc[0]
    x=load('archive',symbol);day=x[0]
    j=np.searchsorted(day,nday(buy));u=np.searchsorted(day,nday(q.sell));i=np.searchsorted(day,nday(q.d0))
    ds=day.astype(int).astype('datetime64[D]').astype(str)
    bars=aligned(x,readhour(symbol),Counter())[0][:,:4]
    p=x[2,i-60:i].max()
    e=bars[4*j+1,0]*1.001
    s=x[6,j]/x[4,j]
    target=2*e-p
    z=np.where(bars[4*(j+1):4*(u+1),1]>=target)[0][0]+4*(j+1)
    assert abs(((2*target*.999+a.proceeds)/3-e*1.002)/(e-p)-q.net)<1.e-6
    y=.557-row*.368
    msg(.045,y+.229,f'{symbol}  {name}   /   {description}',13,ink,True)
    msg(.54,y+.229,f'原退出 {a.net:+.2f}R      分批退出 {q.net:+.2f}R',13,teal,True)
    ax=fig.add_axes([.071,y,.354,.20])
    ids=np.arange(4*j-4,4*j+8)
    candle(ax,bars[ids]*s,p*s)
    ax.axvspan(3.5,7.5,color='#EAF2FF',alpha=.6,zorder=-1)
    ax.set_xticks([0,2,4,7,9,11],[ds[j-1][5:],'14:00','10:30','15:00',ds[j+1][5:],'15:00'])
    mark(ax,4,q.confirmed*s,'o',teal);mark(ax,5,e*s,'^',indigo)
    ax=fig.add_axes([.504,y,.458,.20])
    lo=min(j-4,i);hi=u+3
    candle(ax,x[1:5,lo:hi].T*s,p*s)
    mark(ax,j-lo,e*s,'^',indigo);mark(ax,z//4-lo,target*.999*s,'D',gold);mark(ax,u-lo,a.proceeds*s,'v',ink)
    ticks=np.linspace(lo,hi-1,6).astype(int)
    ax.set_xticks(ticks-lo,[ds[v][5:] for v in ticks])
    msg(.046,y-.070,f'{buy}   首小时收 {q.confirmed*s:.3f}，突破前一小时高点 {bars[4*j-1,1]*s:.3f}',9.8,mut)
    msg(.494,y-.070,f'买 {e*s:.3f}   /   {ds[z//4][5:]} 减仓 {target*.999*s:.3f}   /   {q.sell[5:]} 卖余仓 {a.proceeds*s:.3f}',9.8,mut)
msg(.045,.061,'剑桥科技次日跳空高开。模拟对减仓仅按目标价扣除滑点记账，未计高开的额外收益，菱形可能低于当天最低价。',10,mut)
msg(.045,.031,'案例分别取自首小时分批组的盈利单中位数和最大盈利单，均为历史模拟。分批交易合并计胜负，净 R 已扣双向滑点和费用。',10,mut)
fig.savefig(D/'跨级别案例.png')
plt.close(fig)
