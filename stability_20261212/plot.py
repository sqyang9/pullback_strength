from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
D=Path(__file__).resolve().parent
plt.rcParams.update({'font.sans-serif':['Microsoft YaHei','SimHei'],'axes.unicode_minus':False})
ink='#112f49'
sub='#435e73'
colors=['#879aaa','#006f72','#b45b1d']
labels=['确认后直接观察','等转强，保留原退出','等转强，分批退出']
keys=['base','base5','combo5']
fig=plt.figure(figsize=(12,7.6),facecolor='white')
def txt(x,y,t,s=11,col=ink,b=False,align='left'):
    fig.text(x,y,t,fontsize=s,color=col,weight='bold' if b else 'normal',ha=align)
txt(.05,.923,'等转强后再入场，分批退出提高胜率，也减少了大赢家',20,ink,True)
txt(.05,.866,'按入场年统计每笔平均净盈亏（R）    /    初始风险 3% 至不足 5%    /    往返成本 0.20%    /    日线截至 2026-11-06',11.5,sub)
a=pd.concat([pd.read_csv(D/('archive'+suffix+'_annual.csv')) for suffix in ['','_turn']])
a=a[a.year>=2017].pivot(index='year',columns='rule',values='avg')
ax=fig.add_axes([.082,.509,.865,.274])
x=np.arange(len(a))
for i,(c,k,label) in enumerate(zip(colors,keys,labels)):
    ax.bar(x+(i-1)*.244,a[k],width=.218,color=c,label=label)
ax.set_xticks(x,['2026*' if v==2026 else str(v) for v in a.index])
ax.set_xlim(-.57,9.57)
ax.set_yticks([-1,-.5,0,.5,1])
ax.tick_params(colors=sub,labelsize=10,length=0,pad=6)
ax.set_axisbelow(True)
ax.spines[:].set_visible(False)
ax.grid(axis='y',color='#dae4e9')
ax.axhline(0,color=sub,lw=.9)
ax.legend(frameon=False,loc='lower left',bbox_to_anchor=(-.01,.994),ncol=3,fontsize=11,labelcolor=ink)
data=pd.read_csv(D/'archive_checks.csv').set_index('rule')
for j,(name,col) in enumerate([('策略情景',.05),('笔数',.32),('胜率',.416),('正收益年',.53),('净赚 ≥3R',.644),('每笔净 R',.771),('剔除 2025 年',.944)]):
    txt(col,.402,name,11,sub,False,'left' if j==0 else 'right')
for i,k in enumerate(keys):
    m=data.loc[k]
    y=.343-i*.064
    txt(.05,y,labels[i],12,colors[i] if i else sub,True)
    for ix,(v,col) in enumerate(zip([f'{m.n:,.0f}',f'{m.win:.1%}',f'{m.positive_years:.0f}/10',f'{m.big:.0f} 笔',f'{m.avg:+.3f}',f'{m.ex25:+.3f}R'],[.32,.416,.53,.644,.771,.944])):
        txt(col,y,v,12,ink,ix>=4,'right')
txt(.05,.136,'三种情景的月度重抽样区间都跨过零。分批方案 2025 年贡献 +87.3R，超过十年累计的 +68.8R。',12,ink,True)
txt(.05,.076,'* 2026 年未完，两个转强方案各有 16 笔完整样本。转强限首次确认后五根内，分批方案在 +2R 减半，按最高收盘回撤 8% 保护。',10,sub)
txt(.05,.032,'来源为冻结股票池中可观察完整 60 根日线的严格信号。同股重叠只取第一笔。每笔独立计算，未模拟资金占用及主观取舍。',10,sub)
fig.savefig(D/'年度对照.png',dpi=135)
