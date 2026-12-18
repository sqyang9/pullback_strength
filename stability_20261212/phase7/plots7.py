from export7 import *
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.patches import Rectangle
ink='#122E43';muted='#536B7D';green='#13865C';red='#D35F56';amber='#AE6716';purple='#7C42AF';blue='#3758AC'
plt.rcParams.update({'font.family':'Microsoft YaHei','text.color':ink,'axes.unicode_minus':False,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.spines.bottom':False,'xtick.color':muted,'ytick.color':muted})
def tx(x,y,t,s=11,c=ink,w=False,ha='left'):
    fig.text(x,y,t,size=s,color=c,weight='bold' if w else 'normal',ha=ha,va='center')
def axis(ax):
    ax.tick_params(length=0,pad=5,labelsize=9)
    ax.set_axisbelow(True);ax.grid(axis='y',color='#DFE7EA',lw=.7)
def strip(x,y,width,height,states):
    j=0
    for k in range(1,len(states)+1):
        if k==len(states) or states[k]!=states[j]:
            fig.add_artist(Rectangle((x+j*width/len(states),y),width*(k-j)/len(states),height,fc=green if states[j] else red,ec='none'))
            j=k
data=json.loads((D/'趋势复盘.html').read_text(encoding='utf8').split('const data=')[1].split(', $=id')[0])
g=next(a for a in data if a['group']=='frozen' and a['sym']=='300889' and a['date']=='2025-07-03')
fig=plt.figure(figsize=(12,6.2),dpi=130,facecolor='white')
tx(.045,.937,'第二次兑现跟随股价上移，留下 100 股继续跟踪',18,ink,1)
tx(.045,.866,'300889    /    冻结候选    /    2025 年模拟成交    /    绿为上升，红为下降，短时交替表示方向反复',10.5,muted)
bars=g['bars'];n=len(bars)
tx(.03,.787,'市场',10,muted)
strip(.08,.775,.88,.025,[r[5] for r in bars])
ax=fig.add_axes([.08,.32,.88,.437]);axis(ax)
for i,(dt,o,h,l,c,m,u,t,s) in enumerate(bars):
    ax.axvspan(i-.5,i+.5,fc='#DBF1E6' if u else '#FBE4E2',zorder=-2)
    ax.vlines(i,l,h,color=ink,lw=.8)
    ax.add_patch(Rectangle((i-.31,min(c,o)),.62,max(.01,abs(c-o)),facecolor=ink if c>=o else 'white',ec=ink,lw=.7))
for j,col in [(7,purple),(8,amber)]:ax.plot([b[j] for b in bars],color=col,lw=2)
for k,(day,why,qty,price,left) in enumerate(g['events']):
    i=next(i for i,b in enumerate(bars) if b[0]==day)
    ax.scatter(i,price,marker='^' if k==0 else 'v',s=90,color=[blue,ink,purple,amber][k],edgecolor='white',zorder=5)
    x0=.05+.23*k
    tx(x0,.18,day[5:]+'    '+why,11,[blue,ink,purple,amber][k],1)
    tx(x0,.126,f'{qty} 股 × {price:.2f} 元    余 {left} 股',9.3,muted)
ax.set_xlim(-.5,n-.5);ix=np.linspace(0,n-1,8).astype(int);ax.set_xticks(ix,[bars[i][0][5:] for i in ix])
tx(.05,.048,'个股趋势用底色表示。紫线为移动减仓线，棕线为保护线。股价按买入日等价折算，保护线失守时即使只剩 100 股也退出。',9.5,muted)
fig.savefig(D/'移动止盈.png');plt.close(fig)
z=read('extend_nav');m=read('extend_months')
fig=plt.figure(figsize=(12,6.5),dpi=130,facecolor='white')
tx(.047,.94,'1 月 30 日后，账户连续 183 个交易日未创新高',18,ink,1)
tx(.047,.876,'主数据    /    冻结候选    /    30 万元 · 最多 4 只，含底仓    /    2023 年 1 月至 2026 年 11 月 6 日    /    模拟成交',10,muted)
tx(.047,.807,'市场',10,muted)
q=z[z.label=='archive'].reset_index(drop=True)
strip(.10,.796,.85,.024,q.bull.values)
ax=fig.add_axes([.10,.485,.85,.26]);axis(ax)
peak=q.index[q.day=='2026-01-30'][0];cut=q.index[q.day==END][0]
ax.axvspan(peak,len(q),color='#FCE9DE')
ax.plot((q.nav.values-CASH)/10000,color=blue,lw=1.6)
ax.hlines((q.nav.iloc[peak]-CASH)/10000,peak,len(q),color=red,ls='--')
ax.axvline(cut,color=muted,ls=':')
ax.text(peak+7,.52,'7 月末   119 天\n11 月初 183 天',size=9,color=amber)
ax.set_xlim(0,len(q));ax.set_ylabel('累计盈亏（万元）',size=10);ax.set_xticks([])
tx(.1,.425,'截至 7 月，43 个月里有 22 个月开仓至少 8 笔',11,blue,1)
tx(.61,.425,'8 月到 10 月分别只有 1、8、6 笔',10,amber,1)
ax=fig.add_axes([.10,.132,.85,.226]);axis(ax)
mm=m[m.label=='archive']
ax.bar(np.arange(len(mm)),mm.buys,.7,color=[blue if d<='2026-07' else amber for d in mm.day])
ax.set_xlim(-.7,len(mm)-.3);ax.axhline(8,color=amber,ls='--',lw=1.3);ax.set_ylabel('月开仓数',size=10)
ax.set_xticks(np.arange(0,len(mm),6),mm.day.iloc[::6]);ax.set_yticks([0,4,8,12,16])
tx(.05,.04,'色带表示市场方向，浅橙为未恢复期，竖虚线为 7 月末。下图横虚线为月 8 笔，分批卖出不重复计数。11 月只到 6 日。',9.5,muted)
fig.savefig(D/'收益与频率.png');plt.close(fig)
