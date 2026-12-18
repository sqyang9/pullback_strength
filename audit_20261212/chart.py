"""Render the static strategy review from check.py outputs."""
from pathlib import Path
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd

root = Path(__file__).resolve().parent
s = pd.read_csv(root/'strict.csv')
t = pd.read_csv(root/'open_test.csv')
b = json.loads((root/'baseline.json').read_text(encoding='utf8'))
y = s.groupby(s.d0.str[:4]).r_trail.agg(['count','mean'])
print(t.groupby(t.d0.str[:4]).net.agg(['size','mean']))
print('ex 14-15',s.loc[~s.d0.str[:4].isin(['2014','2015']),'r_trail'].mean())
plt.rcParams.update({'font.sans-serif':['Microsoft YaHei','SimHei'],'axes.unicode_minus':False})
ink, gray, teal, red = '#132e44','#49637a','#03786e','#b3442f'
fig=plt.figure(figsize=(12,7.6),facecolor='white')
def label(x,y,text,sz=12,color=ink,bold=False,align='left'):
    fig.text(x,y,text,fontsize=sz,color=color,weight='bold' if bold else 'normal',ha=align)
label(.05,.93,'突破回踩  /  2017 年以来，移动止盈平均每笔接近持平',21,ink,True)
label(.05,.88,'截至 2026-11-06   ·   按突破年份分组   ·   严格信号 2,290 笔，其中 2,278 笔有完整 60 日窗口',12,gray)
label(.05,.807,'按确认日收盘价模拟入场，年度平均每笔盈亏（R）',14,ink,True)
ax=fig.add_axes([.066,.502,.905,.26])
ax.set(ylim=(-1.12,3.32),xlim=(-.55,len(y)-.45))
ax.set_xticks(range(len(y)),[str(i)+('*' if i=='2026' else '') for i in y.index])
ax.set_yticks([-1,0,1,2,3])
ax.tick_params(length=0,colors=gray,labelsize=10,pad=6)
ax.spines[:].set_visible(False)
ax.set_axisbelow(True)
ax.grid(axis='y',color='#e4ebf1')
ax.axhline(0,color='#849aaf',lw=1)
for i,v in enumerate(y['mean']):
    col=teal if v>0 else red
    ax.bar(i,v,width=.61,color=col)
    ax.text(i,v+(.06 if v>0 else -.07),f'{v:+.2f}',ha='center',va='bottom' if v>0 else 'top',color=col,fontsize=9)
label(.05,.421,'* 2026 年仅含 115 笔完整样本。1R 为入场价到前高的初始风险。上图未扣交易成本。',10.5,gray)
label(.05,.345,'20 日内上涨 10% 的比例',14,ink,True)
label(.545,.345,'次日开盘入场压力测试',14,ink,True)
for i,(name,v,color) in enumerate([('随机时点',b['hit10'],gray),('严格信号',s.mfe20.ge(.1).mean(),teal),('严格信号先达标¹',s.target_first.mean(),ink)]):
    r=.279-.065*i
    label(.05,r,name,11)
    fig.add_artist(plt.Rectangle((.196,r-.002),.49*v,.021,transform=fig.transFigure,color=color))
    label(.466,r,f'{v:.2%}',11,color,True,'right')
for x,name in [(.545,'突破年份'),(.749,'笔数'),(.842,'成本前'),(.948,'成本后')]:
    label(x,.286,name,11,gray,False,'left' if x==.545 else 'right')
for i,(name,d) in enumerate([('2009–2016',t[t.d0<'2017']),('2017–2026',t[t.d0>='2017'])]):
    row=.223-i*.068
    label(.545,row,name)
    label(.749,row,f'{len(d):,}',12,ink,False,'right')
    for x,v in [(.842,d.gross.mean()),(.948,d.net.mean())]:
        label(x,row,f'{v:+.3f}R',12,teal if v>0 else red,True,'right')
label(.05,.081,'¹ 先达标指先涨至目标、此前未跌破前高。同日顺序不明按保守口径计，测算上限为 28.03%。随机基准为 196,080 个时点。',10,gray)
label(.05,.036,'压力测试仅纳入次日开盘仍在价带内的样本，买入日破位则下日开盘退出，假设往返成本 0.20%。未模拟涨跌停及资金限制。',10,gray)
fig.savefig(root/'review.png',dpi=150)
