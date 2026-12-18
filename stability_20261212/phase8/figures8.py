from decompose8 import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ink='#17354C';blue='#3356AE';green='#0E8561';red='#C24E45';mute='#577081';gold='#A36512'
plt.rcParams.update({'font.family':'Microsoft YaHei','axes.unicode_minus':False,'text.color':ink,'axes.spines.top':False,'axes.spines.bottom':False,'axes.spines.left':False,'axes.spines.right':False,'xtick.color':mute,'ytick.color':mute})
def tx(x,y,t,size=11,col=ink,w=0):
    fig.text(x,y,t,size=size,color=col,weight='bold' if w else 'normal',va='center')
def axx(rect):
    ax=fig.add_axes(rect);ax.tick_params(length=0,pad=6,labelsize=10);ax.set_axisbelow(True);ax.grid(axis='y',color='#DFE9E9',lw=.75)
    return ax
def bars(ax,t,key,names):
    u=t[t.feature==key]
    x=np.arange(len(names))
    for k,(col,m) in enumerate([(green,'hit1'),(red,'quick')]):
        val=u[m].to_numpy()*100
        ax.bar(x+(k-.5)*.34,val,.30,color=col)
        for xx,y in zip(x+(k-.5)*.34,val):ax.text(xx,y+1.5,f'{y:.1f}',ha='center',color=col,size=10)
    ax.set_xticks(x,[i+'\n'+str(n)+' 次' for i,n in zip(names,u.n)]);ax.set_ylim(0,80);ax.set_yticks([0,20,40,60,80],[f'{i}%' for i in [0,20,40,60,80]])
fig=plt.figure(figsize=(12,6.3),dpi=125)
tx(.05,.935,'前高守住以后，哪种回踩更容易走出第一段？',18,ink,1)
tx(.05,.862,'市场偏强   /   60 日前高   /   2023 年 1 月至 2026 年 7 月   /   满足午后入场条件且可观察后续 20 日的 529 个突破事件',10,mute)
tx(.05,.777,'■   破位前触及 1R',11,green,1);tx(.27,.777,'■   入场日至随后两天内破位',11,red,1)
tx(.067,.684,'突破后经过的交易日',12,ink,1);tx(.55,.684,'昨收高出 20 日均线的幅度',12,ink,1)
g=read('groups');t=g[(g.scope=='60')&g.bull&(g.tag=='archive')]
bars(axx([.075,.263,.39,.36]),t,'length',['第 1 天','2–4 天','5–10 天','11–25 天'])
bars(axx([.557,.263,.41,.36]),t,'speed',['≤3%','3%–8%','8%–15%','>15%'])
tx(.05,.105,'两种结果可以同时出现。1R 为入场价与突破位之差，次日起统计触及，破位当日按先破位处理。每个突破锚点只取首个可执行机会。',9.4,mute)
tx(.05,.052,'这是机会层面的历史统计，未限制名额。两个分组分别统计，不能把各自比例直接当成组合胜率。',9.4,mute)
fig.savefig(D/'回踩位置.png');plt.close(fig)
z=pd.concat([read('nav'),read('size_nav')])
fig=plt.figure(figsize=(12,7),dpi=125)
tx(.05,.943,'同一套突破回踩信号，风险分配如何影响净值？',18,ink,1)
tx(.05,.868,'30 万元 · 最多四只 · 底仓计入上限    /    2023 年 1 月至 2026 年 7 月    /    计费后历史模拟，未连接账户',10,mute)
tx(.05,.788,'累计净盈亏（万元）',11,ink,1)
ax=axx([.084,.423,.866,.325])
for j,(mode,col,txt) in enumerate([('equal',mute,'等风险'),('tier',gold,'按个股强度'),('market',green,'按市场背景'),('guard',blue,'强弱与位置联合')]):
    q=z[(z.start=='2023-01-01')&(z.end=='2026-07-31')&(z.label=='reserve')&(z['mode']==mode)]
    ax.plot((q.nav.values-300000)/1e4,color=col,lw=1.5)
    tx(.26+.176*j,.79,txt,10,col,1)
ax.set_xlim(0,len(q));ix=np.linspace(0,len(q)-1,8).astype(int);ax.set_xticks(ix,q.day.iloc[ix].str[:7])
tx(.05,.303,'固定同一批成交和总风险后，按市场背景分配的历史增量更大',12,ink,1)
t=read('same_entries');t=t[(t.label=='reserve')&(t.start=='2024-01-01')]
for i,(k,name) in enumerate([('tier','仅个股趋势分'),('demand','仅市场背景')]):
    tx(.065,.225-.066*i,name,10,ink,1)
    for j,(tag,src) in enumerate([('archive','主数据'),('factor','对照数据')]):
        row=t[(t.tag==tag)&(t.method==k)].iloc[0]
        tx(.25+j*.37,.225-.066*i,f"{src}  {row['diff']:+.2f}R     区间 [{row.low:.1f}, {row.high:.1f}]",10,blue if i==0 else green)
tx(.05,.06,'下表为 2024 年起同区间，按实际初始风险归一。三个月分块重抽样的 95% 范围均跨零，增益仍有不确定性。上图按实际股数模拟。',9.5,mute)
fig.savefig(D/'仓位分配.png');plt.close(fig)
s=read('sizing')
print(s[(s.start=='2023-01-01')&(s.clock=='normal')][['mode','end','risk','closed_win','above8','months','streak','2023','2024','2025','2026']].round(4).to_string(index=False))
v=read('size_trades')
print(v[(v.tag=='factor')&(v.end=='2026-07-31')].groupby(['mode','bull']).pnl.agg(['sum','size']))
u=read('omit');print(u[u['mode']=='market'][['tag','start','test','net']])
t=read('trades');t=t[(t.start=='2023-01-01')&(t.end=='2026-07-31')&(t.label=='reserve')&(t['mode']=='equal')]
print(t.groupby('bull').pnl.agg(['size','sum']))
print(t.groupby(t.buy.str[:4]).pnl.sum())
print(read('groups').query("tag=='archive' and scope=='60' and bull==True and feature=='speed'").n.sum())
protected()
