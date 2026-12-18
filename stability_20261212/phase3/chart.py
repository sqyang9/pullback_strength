from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
D=Path(__file__).resolve().parent
plt.rcParams.update({'font.family':'Microsoft YaHei','axes.unicode_minus':False})
ink='#112F46';mut='#50677C';teal='#006F68';rust='#AB422A';indigo='#3E5398';grid='#DBE4EA'
fig=plt.figure(figsize=(14,10.1),dpi=145,facecolor='white')
def t(x,y,text,size=11,c=ink,w=0,al='left'):
    fig.text(x,y,text,fontsize=size,color=c,fontweight='bold' if w else 'normal',va='center',ha=al)
def box(x,y,w,h,col):
    fig.add_artist(Rectangle((x,y),w,h,facecolor=col,edgecolor='none',zorder=0))
def rule(y):box(.04,y,.92,.001,grid)
def read(name):return pd.read_csv(D/(name+'.csv')).query("start==2023 and source=='archive'")
m=read('monthly').query("cap==False and style=='base'")
s=read('summary').query("cap==False and style=='base'")
x=read('morning_month');y=read('morning_summary')
labels=['日线等待转强','原严格日线','严格日线后等小时转强','日突破后等小时突破','仅首小时突破，原退出','仅首小时突破，分批退出']
records=[s[s.rule==key].iloc[0] for key in ['W','A','B','F']]+[y[y['style']==key].iloc[0] for key in ['base','H']]
months=[m[m.rule==key] for key in ['W','A','B','F']]+[x[x['style']==key] for key in ['base','H']]
t(.04,.95,'交易机会变多了，净盈利月份增加了多少？',22,ink,1)
t(.04,.902,'2023 年 1 月至 2026 年 7 月  /  43 个日历月  /  每月笔数和买入天数均为中位数，含空白月',11.6,mut)
pos=[.04,.29,.374,.455,.546,.637,.737,.844,.955]
for i,title in enumerate(['信号与退出','总笔数','月笔数','月天数','净胜率','最长连亏','净盈利月','合计 R','去 2025 R']):
    t(pos[i],.844,title,10.8,mut,0,'right' if i else 'left')
rule(.822)
for j,(name,r) in enumerate(zip(labels,records)):
    level=.792-j*.049
    if j==5:box(.032,level-.024,.935,.048,'#E4F3F0')
    for i,v in enumerate([name,f'{r.n:,}',f'{r.med:.0f}',f'{r.days:.0f}',f'{r.win:.1%}',r.streak,f'{r.positive} / 43',f'{r.net:+.2f}',f'{r.ex25:+.2f}']):
        color=ink if i<7 else teal if not v.startswith('-') else rust
        if not i and j in [4,5]:color=teal
        t(pos[i],level,v,10.6 if i==0 else 11.4,color,j==5,'right' if i else 'left')
rule(.518)
t(.04,.474,'每个方格代表一个平仓月',14,ink,1)
for xx,text,c in [(.37,'整月净盈利','#007A71'),(.543,'有盈利单，整月未盈利','#E4A54F'),(.777,'无盈利单或未平仓','#D2DEE7')]:
    box(xx,.467,.012,.016,c);t(xx+.018,.474,text,9.9,mut)
left=.252;dx=.0163
for k,year in enumerate(['2023','2024','2025','2026']):
    x0=left+12*k*dx
    t(x0,.427,year+' 年',10,mut,1)
    for month in ([1,4,7,10] if k!=3 else [1,4,7]):
        t(x0+(month-1)*dx+.007,.404,str(month),8.5,mut,0,'center')
for j,(name,mo) in enumerate(zip(labels,months)):
    assert len(mo)==43
    yy=.378-.032*j
    t(.04,yy,name,9.9,teal if j>3 else ink,j==5)
    for idx,a in enumerate(mo.itertuples()):
        col='#007A71' if a.realized>0 else '#E4A54F' if a.good>0 else '#D2DEE7'
        box(left+dx*idx,yy-.011,.014,.022,col)
    for k in [12,24,36]:box(left+k*dx-.0018,yy-.014,.0014,.028,ink)
rule(.188)
t(.04,.154,'首小时分批版有 40 个月出现盈利单，只有 15 个月合计净盈利。',13.5,teal,1)
t(.04,.116,'2024 年 10 月 14 日、17 日两批共 49 笔，贡献 +93.07R。若同一买入日合计只承担 1R 并均分，全期降至 −24.80R。',10.8,ink)
t(.04,.071,'分批版在可卖时触及 +1R 卖出三分之二，余仓沿用日线退出。每笔净收益归最终卖出月，右侧总 R 包含 7 月后才卖出的样本。',9.8,mut)
t(.04,.041,'首小时子组是事后探索。收益按买入年归组，每笔初始风险 1R，已扣往返费用 0.20% 和单边滑点 0.10%。未限制同时持仓，非账户收益率。',9.8,mut)
fig.savefig(D/'频率与收益.png')
plt.close(fig)
