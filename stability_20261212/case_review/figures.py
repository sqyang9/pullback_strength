from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import pandas as pd
import json, numpy as np
D=Path(__file__).resolve().parent
plt.rcParams.update({'font.family':'Microsoft YaHei','axes.unicode_minus':False})
ink='#102D42';gray='#48637a';indigo='#4755AA';teal='#00776D';neg='#A53A24';grid='#dee6eb';gold='#A05D02'
def text(x,y,t,s=11,col=ink,bold=False,align='left'):
    fig.text(x,y,t,fontsize=s,color=col,weight='bold' if bold else 'normal',ha=align)
def rule(x,x2,y):
    fig.add_artist(Line2D([x,x2],[y,y],color=grid,lw=.85))
def annual():
    global fig
    fig=plt.figure(figsize=(13,8.6),facecolor='white')
    q=pd.read_csv(D/'distribution.csv',dtype={'year':str})
    text(.042,.933,'等待转强有 6 个盈利年份，逐年去掉最大赢家后只剩 2 个',21,ink,True)
    text(.043,.876,'按模拟买入年份统计   /   每笔承担 1R 初始风险   /   已扣 0.20% 往返费用及买卖各 0.10% 滑点',12,gray)
    for left,title,color,key in [(.042,'原策略',indigo,'base'),(.526,'等待转强',teal,'base5')]:
        sub=q[q.rule==key].set_index('year')
        text(left,.805,title,15,color,True)
        for xx,t in [(0,'年份'),(.092,'笔数'),(.162,'胜率'),(.227,'单笔 R'),(.346,'年度净 R'),(.439,'去最大¹')]:
            text(left+xx,.758,t,10.3,gray,False,'right' if xx else 'left')
        rule(left,left+.44,.741)
        for i,yr in enumerate([str(y) for y in range(2017,2027)]+['全段','去2025']):
            row=sub.loc[yr];y=.703-i*.047
            if i==10:rule(left,left+.44,y+.034)
            if i==8:fig.add_artist(Rectangle((left-.007,y-.012),.457,.045,fc='#e8f5f2',zorder=-1))
            bold=i>=10 or i==8
            text(left,y,yr+('*' if i==9 else ''),10.7,ink,bold)
            for x,v in [(.092,f'{row.n:,.0f}'),(.162,f'{row.win:.1%}'),(.227,f'{row.avg:+.3f}')]:
                text(left+x,y,v,10.2,ink,bold,'right')
            mid=left+.264
            if i<10:
                w=.061*row.net/125
                fig.add_artist(Rectangle((mid,y-.003),w,.021,fc=neg if w<0 else color,alpha=.82,zorder=1))
                fig.add_artist(Line2D([mid,mid],[y-.012,y+.029],lw=.7,color=gray))
                text(mid+max(w,0)+.004,y,f'{row.net:+.2f}',10,ink,bold)
            else:text(left+.346,y,f'{row.net:+.2f}',10.6,color,bold,'right')
            text(left+.439,y,f'{row.exbest:+.2f}',10.1,neg if row.exbest<0 else color,bold,'right')
    text(.042,.125,'2024 年原策略赚 46.65R，等待转强亏 17.69R。2025 年等转强赚 124.04R，占其全期净收益的 93.4%。',12,ink,True)
    text(.042,.075,'¹ 去最大指在该行样本内剔除净收益最高的一笔。去 2025 行再剔除剩余样本的最大一笔。原策略 2020 年单笔均值约 +0.00027R。',10.5,gray)
    text(.042,.035,'* 2026 年仅含 7 月 31 日前确认且有 60 根完整后续日线的样本。数据来自冻结股票池。净 R 为模拟交易之和，不代表账户收益率。',10.5,gray)
    fig.savefig(D/'年度分布.png',dpi=150)
    plt.close(fig)

pages=[
[('300889','2025-07-04','同一卖点，晚买反而少赚'),('600410','2026-03-19','等待避开入场日破位'),
 ('301018','2024-11-04','快速上涨，收盘越过价带'),('301123','2025-07-18','原开盘越界，后来出现机会')],
[('300654','2023-02-24','同日卖出，晚买降低了风险宽度'),('300378','2025-02-25','推迟一天仍然止损'),
 ('300203','2025-05-16','浮盈回吐，跳空跌破移动线'),('300050','2024-09-13','已转强，次日开盘又越界')]]
def cases(data,parts,page):
    global fig
    fig=plt.figure(figsize=(14,10),facecolor='white')
    text(.039,.94,'同一突破信号下，两套策略在哪里进出？' if page==1 else '止损、踏空与浮盈回吐，交易路径有何不同？',21,ink,True)
    text(.04,.894,'▲ 买入   ▼ 卖出',12,ink,True)
    text(.188,.894,'原策略',12,indigo,True)
    text(.261,.894,'等待转强',12,teal,True)
    text(.35,.894,'深色倒三角为相同卖点     |     金色虚线为前高     |     灰色竖线为首次确认     |     红涨绿跌',11,gray)
    for n,(code,date,desc) in enumerate(parts):
        r=data[code,date]
        left=.04+(n%2)*.487
        top=.828-(n//2)*.378
        text(left,top,date[:4]+'   '+code+'  '+r['n']+'    '+desc,12.6,ink,True)
        a,b=r['a'],r['b']
        bars=r['bars'];j=r['j']
        end=min(len(bars),max(j+9,a.get('e',j),b.get('e',j))+4)
        lo=max(0,j-10)
        step=max(1,int(np.ceil((end-lo)/6)))
        ax=fig.add_axes([left+.034,top-.238,.399,.208])
        vals=np.array([q[1:] for q in bars[lo:end]])
        limits=[vals[:,2].min(),vals[:,1].max(),r['p']]+[d[k] for d in [a,b] for k in ['bp','ep'] if k in d]
        mn,mx=min(limits),max(limits); span=mx-mn
        ax.set_xlim(lo-1,end);ax.set_ylim(mn-.1*span,mx+.10*span)
        ax.set_axisbelow(True)
        ax.grid(axis='y',color=grid,lw=.7)
        ax.axvline(j,color='#8192a1',alpha=.75,lw=1.05)
        ax.axhline(r['p'],color=gold,ls='--',lw=1.2)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0,labelsize=9,colors=gray,pad=4)
        ax.yaxis.set_major_locator(MaxNLocator(5))
        ticks=np.arange(lo,end,step)
        ax.set_xticks(ticks,[bars[q][0][5:] for q in ticks])
        for idx,(o,h,l,c) in enumerate(vals,lo):
            col='#ce5e54' if c>=o else '#27967a'
            ax.vlines(idx,l,h,color=col,lw=1,zorder=2)
            ax.add_patch(Rectangle((idx-.315,min(o,c)),.63,max(abs(o-c),.003*span),fc=col,alpha=.8,zorder=2))
        same=('e' in a and 'e' in b and a['e']==b['e'] and abs(a['ep']-b['ep'])<1e-5)
        for pos,(title,t,color) in enumerate([('原策略',a,indigo),('等转强',b,teal)]):
            y=top-.296-pos*.034
            text(left,y,title,10.7,color,True)
            if 'e' in t:
                bk,ek=t['b'],t['e']
                ts=lambda idx:bars[idx][0][5:]
                ax.scatter([bk],[t['bp']],marker='^',s=128,color=color,edgecolor='white',lw=1,zorder=6)
                if not same or pos==0:
                    ax.scatter([ek],[t['ep']],marker='v',s=128,color=ink if same else color,edgecolor='white',lw=1,zorder=6)
                text(left+.066,y,f"{ts(bk)} 买 {t['bp']:.3f}   →   {ts(ek)} 卖 {t['ep']:.3f}",10.5,ink)
                text(left+.441,y,f"{t['r']:+.2f}R",11.2,color,True,'right')
            else:
                why=t['why']
                if why=='五根内未转强':why='五根内没有收涨且收盘仍在价带的交易日'
                text(left+.066,y,'未成交  ·  '+why,10.4,gray)
    rule(.04,.965,.083)
    text(.04,.051,'价格按首次确认日的复权坐标显示，单位元，三角标记含模拟滑点。图仅截取确认附近至退出，案例按机制挑选，不代表平均表现。',11,gray)
    text(.04,.019,'成交按次日开盘模拟。申菱环境于 2025 年 1 月 27 日卖出。' if page==1 else '世纪天鸿期间有除权，图示卖价按确认日坐标换算。两种策略均以最高收盘回撤 15% 和前高中较高者为保护线。',10,gray)
    fig.savefig(D/f'案例对照{page}.png',dpi=140)
    plt.close(fig)
if __name__=='__main__':
    annual()
    data={(r['s'],r['bars'][r['j']][0]):r for r in json.loads((D/'data.json').read_text(encoding='utf8'))}
    for i,examples in enumerate(pages,1):cases(data,examples,i)
