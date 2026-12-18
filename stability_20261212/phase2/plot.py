from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import pandas as pd
import numpy as np
D=Path(__file__).resolve().parent
plt.rcParams.update({'font.family':'Microsoft YaHei','axes.unicode_minus':False})
ink='#142f45'; grey='#53697b'; teal='#006b63'; orange='#be502b';grid='#dae4eb';slate='#6d8aa8'
fig=plt.figure(figsize=(12,8.7),facecolor='white')
def txt(x,y,t,s=11,c=ink,b=False,a='left'):
    fig.text(x,y,t,fontsize=s,color=c,weight='bold' if b else 'normal',ha=a)
def line(x,x2,y):
    fig.add_artist(Line2D([x,x2],[y,y],color=grid,linewidth=1))
def tab(file):
    d=pd.read_csv(D/(file+'.csv'))
    return d[(d.source=='archive')&(d.start==2017)&(d.scenario=='slip')].copy()
s=tab('summary').set_index('rule')
a=tab('annual')
a=a[a.rule=='base5'].sort_values('date')
c=pd.read_csv(D/'attribution.csv')
txt(.045,.942,'等转强后保留原退出，十年净收益的 93% 来自 2025 年',20,ink,True)
txt(.045,.893,'2017 年至 2026 年 7 月确认的 1,702 个机会   /   次日开盘模拟   /   往返成本 0.20%，买卖各加 0.10% 滑点',11.5,grey)
line(.045,.955,.867)
txt(.045,.817,'三种方案的每笔平均净收益（R）',14,ink,True)
for x,key in [(.046,'按每笔 1R 计'),(.275,'成交笔数'),(.405,'全部年份'),(.557,'剔除 2025'),(.695,'胜率'),(.83,'净赚 ≥3R'),(.946,'最长连亏')]:
    txt(x,.766,key,10.5,grey,False,'left' if x<.1 else 'right')
for i,(k,name) in enumerate(zip(['base','base5','combo5'],['确认后直接模拟','转强后保留原退出','转强后分批退出'])):
    r=s.loc[k]
    y=.707-.056*i
    txt(.046,y,name,12,teal if i==1 else ink,i==1)
    for x,t in [(.275,f'{r.n:,.0f}'),(.405,f'{r.raw_mean:+.3f}'),(.557,f'{r.raw_ex25:+.3f}'),(.695,f'{r.win_rate:.1%}'),(.83,f'{r.big:.0f} 笔'),(.946,f'{r.streak:.0f} 笔')]:
        txt(x,y,t,12,orange if t.startswith('-') else teal if t.startswith('+') else ink,x in [.405,.557],'right')
line(.045,.955,.56)
txt(.045,.506,'转强后保留原退出，每年净 R 合计',13,ink,True)
txt(.045,.462,'2025 年赚 124.0R，其余年份合计赚 8.8R。',10.5,grey)
ax=fig.add_axes([.082,.213,.445,.215])
ax.spines[:].set_visible(False)
ax.tick_params(length=0,labelsize=9,colors=grey,pad=6)
ax.set_axisbelow(True)
ax.grid(axis='y',color=grid)
ax.set_ylim(-34,150)
ax.set_xlim(-.55,9.55)
ax.set_yticks([-25,0,50,100,150])
ax.set_xticks(range(10),[str(x)[-2:]+('*' if x==2026 else '') for x in a.date])
ax.axhline(0,color=grey,lw=.8)
for i,v in enumerate(a.net):
    col=teal if v>=0 else orange
    ax.bar(i,v,color=col,width=.63)
    ax.text(i,v+(3 if v>=0 else -3),f'{v:+.1f}',color=col,fontsize=8.8,ha='center',va='bottom' if v>=0 else 'top')
txt(.575,.506,'按前晚待选数量拆分收益',13,ink,True)
txt(.575,.462,'同日共享 1R 时，未成交的份额留空。',10.5,grey)
for x,t in [(.575,'待选'),(.708,'天数'),(.827,'每笔 1R'),(.95,'同日 1R')]:
    txt(x,.407,t,10.5,grey,False,'left' if x<.6 else 'right')
for i,(_,v) in enumerate(c.iterrows()):
    y=.349-i*.053
    txt(.575,y,['1 只','2 只','≥3 只'][i],11)
    txt(.708,y,f'{v.days:.0f}',11,ink,False,'right')
    for x,val in [(.827,v.total),(.95,v.capped)]:
        txt(x,y,f'{val:+.1f}',11,teal if val>0 else orange,True,'right')
line(.575,.95,.226)
for x,t in [(.575,'合计'),(.708,'376'),(.827,'+132.8'),(.95,'+17.2')]:
    txt(x,.185,t,11,ink,True,'left' if x<.6 else 'right')
txt(.045,.125,'三种方案的日期聚类区间均跨零。信号密集的 28 天中，11 天盈利、17 天亏损，不能据此推断下次也会盈利。',11.3,ink,True)
txt(.045,.075,'* 横轴为入场年份的后两位。2026 年只含部分数据。1R 为入场价至前高的风险。两种分配方式总风险不同，不能仅按累计收益比较。',9.8,grey)
txt(.045,.035,'来源为本地冻结严格信号与日线。止损宽度含 3%、不含 5%。逐笔累计未模拟账户资金、交易队列和所有涨跌停限制。',9.8,grey)
fig.savefig(D/'稳定性对照.png',dpi=150)
