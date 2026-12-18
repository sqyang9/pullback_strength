from feed import *
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt, dates as mdates
from matplotlib.patches import Rectangle
ink='#102B43';muted='#506881';grid='#DFE7ED';teal='#007C74';blue='#4252B2';rust='#AD482A';red='#BD3B34'
plt.rcParams.update({'font.family':'Microsoft YaHei','axes.unicode_minus':False,'text.color':ink,'axes.spines.top':False,
                     'axes.spines.right':False,'axes.spines.left':False,'axes.spines.bottom':False,'xtick.color':muted,'ytick.color':muted})
def tx(x,y,txt,size=11,color=ink,b=False,align='left'):
    fig.text(x,y,txt,size=size,color=color,ha=align,va='center',weight='bold' if b else 'normal')
def clean(ax):
    ax.tick_params(length=0,pad=6,labelsize=9);ax.set_axisbelow(True);ax.grid(axis='y',color=grid,linewidth=.8)
def axis(ax):
    clean(ax);ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=[1,7]));ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y.%m'))
    ax.set_xlim(pd.Timestamp('2023-01-01'),pd.Timestamp('2026-08-01'))
cols={'ref':muted,'steady':blue,'active':teal}
labels={'ref':'上轮预留','steady':'均衡版','active':'增频版'}
s=pd.read_csv(D/'validation.csv').query("start=='2023-01-01'")
z=pd.read_csv(D/'marks.csv',parse_dates=['date']).query("time=='now'")
fig=plt.figure(figsize=(12,8),dpi=130,facecolor='white')
tx(.05,.945,'买入日增加了 61 天，最长未创新高期仍有 353 个交易日',18,ink,1)
tx(.05,.895,'2023.01 — 2026.07    /    43 个月    /    逐日含浮盈亏    /    R 为统一的初始风险单位，非收益率',10,muted)
xs=[.05,.235,.356,.48,.60,.714,.836,.95]
for i,n in enumerate(['研究方案','开仓 / 天数','胜率','净收益','去前三笔','晚一小时','最大回撤','盈利月']):
    tx(xs[i],.827,n,10,muted,False,'right' if i else 'left')
for j,name in enumerate(cols):
    v=s[(s.label==name)&(s.time=='now')].iloc[0];late=s[(s.label==name)&(s.time=='late')].net.iloc[0]
    for i,n in enumerate([labels[name],f'{v.n} / {v.days}',f'{v.win:.1%}',f'{v.net:+.2f}R',f'{v.ex3:+.2f}R',f'{late:+.2f}R',f'{v.dd:.2f}R',f'{v.months_pos} / 43']):
        tx(xs[i],.785-j*.042,n,11,rust if n.startswith('-') else cols[name],True,'right' if i else 'left')
ax=fig.add_axes([.083,.39,.86,.21]);axis(ax)
tx(.05,.64,'距账户前高的回撤  /  R',12,ink,1)
for name,col in cols.items():
    a=z[z.label==name];ax.plot(a.date,a.dd,color=col,lw=1.35,alpha=.95)
ax.set_yticks([-16,-12,-8,-4,0]);ax.set_ylim(-17,1)
tx(.05,.302,'每月实际买入天数',12,ink,1);tx(.26,.302,'同一天买两只计一天。2024 年 8 月，两版都没有买入。',10,muted)
ax=fig.add_axes([.083,.107,.86,.151]);clean(ax)
m=pd.read_csv(D/'months.csv').query("time=='now'")
for i,name in enumerate(['ref','active']):
    a=m[m.label==name];ax.bar(np.arange(43)+.39*i-.195,a.days,width=.38,color=cols[name],label=labels[name])
ax.set_xticks(np.arange(0,43,6),a.date.iloc[::6].str.replace('-','.'));ax.set_xlim(-.65,42.65);ax.set_yticks([0,3,6,9,12])
tx(.05,.033,'增频版最多持有 8 只，上轮预留最多 4 只。两版每日新增风险最多 1R、在仓原始风险最多 4R。历史探索，未接入正式策略。',9.4,muted)
fig.savefig(D/'频率与回撤.png');plt.close(fig)
trades=pd.read_csv(D/'realizations.csv',dtype={'sym':str}).query("label=='active'")
fills=pd.read_csv(D/'fills.csv',dtype={'sym':str}).query("label=='active' and time=='now'")
fig=plt.figure(figsize=(12,6.1),dpi=130,facecolor='white')
tx(.05,.936,'同一笔买入，多兑现一次会怎样？',18,ink,1)
tx(.05,.86,'两例均在 +1 倍初始价差卖 2/3。新方案在 +4 倍再卖原仓的 1/4，余下 1/12 跟踪。图示按收益差最大和最小选取。',10,muted)
for k,r in enumerate([trades.nsmallest(1,'impact').iloc[0],trades.nlargest(1,'impact').iloc[0]]):
    a=fills[(fills.sym==r.sym)&(fills.buy==r.buy)].iloc[0]
    data=load('archive',r.sym)
    days,o,h,l,c,v,rc=data
    start=np.searchsorted(days,nday(r.buy))-3;end=np.searchsorted(days,nday(r.sell))+3
    ids=np.arange(start,end);pos=.05+.49*k
    tx(pos,.765,f'{r.sym}     {r.buy} 至 {r.sell}',12,ink,1)
    tx(pos,.70,f'原退出 {r.prior:+.2f}R     分段兑现 {r.after:+.2f}R     差额 {r.impact:+.2f}R',11,rust if k==0 else teal,1)
    ax=fig.add_axes([pos+.04,.27,.38,.365]);clean(ax)
    for i in ids:
        col='#c54336' if c[i]>=o[i] else teal
        ax.vlines(i,l[i],h[i],color=col,linewidth=1)
        ax.add_patch(Rectangle((i-.32,min(c[i],o[i])),.64,max(.0005*a.entry,abs(c[i]-o[i])),color=col))
    ax.set_xticks(np.linspace(ids[0],ids[-1],4).astype(int));ax.set_xticklabels([date(days[i])[5:] for i in ax.get_xticks()])
    ax.axhline(a.initial_stop,color=rust,lw=1,ls='--')
    for dt,px,col,mk in [(r.buy,a.entry,blue,'^'),(r.part,a.target1,ink,'o'),(r.trim,r.target, '#D68200','D')]:
        ax.scatter(np.searchsorted(days,nday(dt)),px,color=col,edgecolors='white',lw=.5,s=58,marker=mk,zorder=5)
    ax.axvline(np.searchsorted(days,nday(r.sell)),ls=':',color=ink)
    tx(pos,.168,f'买入 {r.buy[5:]}    首次兑现 {r.part[5:]}    再次兑现 {r.trim[5:]}    最终退出 {r.sell[5:]}',9.5,muted)
tx(.05,.09,'▲  买入',10,blue,True);tx(.17,.09,'●  首次兑现',10,ink,True);tx(.33,.09,'◆  再次兑现',10,'#B16100',True)
tx(.49,.09,'横虚线为初始止损，竖虚线为最终退出日。纵轴为归档复权价。',9.3,muted)
tx(.05,.036,'左图前两次兑现发生在同一天。图中为模型模拟成交，两笔都按 0.5R 初始风险计算。',9.3,muted)
print(fills[fills.sym.isin(trades.sort_values('impact').iloc[[0,-1]].sym)][['buy','sym','weight']])
fig.savefig(D/'分段兑现案例.png');plt.close(fig)
