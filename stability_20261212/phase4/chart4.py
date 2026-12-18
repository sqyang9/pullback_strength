from book import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.dates as md
from matplotlib.patches import Rectangle
import matplotlib.pyplot as plt
plt.rcParams.update({'font.family':'Microsoft YaHei','axes.unicode_minus':False})
ink='#102D42';gray='#48637a';blue='#4755AA';teal='#00776D';neg='#AB442C';grid='#DEE6EB';gold='#91550B'
def text(x,y,t,s=11,col=ink,bold=False,align='left'):
    fig.text(x,y,t,fontsize=s,color=col,weight='bold' if bold else 'normal',ha=align,va='center')
def box(x,y,w,h,col):
    fig.add_artist(Rectangle((x,y),w,h,facecolor=col,edgecolor='none',zorder=0))
def line(y):box(.04,y,.92,.001,grid)
s=pd.read_csv(D/'replication.csv')
s=s[(s.scenario=='normal')&(s.period=='history')&(s.k==1)&(s['style']=='H')].set_index('env')
a=pd.read_csv(D/'daily_path.csv',parse_dates=['date'])
fig=plt.figure(figsize=(13.3,9.1),dpi=150,facecolor='white')
text(.04,.947,'预留仓位后，每月买入从 2 天增加到 4 天，回撤也更深',20,ink,1)
text(.04,.896,'2023 年 1 月至 2026 年 7 月　·　日线突破后首小时确认　·　每次只选一只，最多四只在仓　·　下表按模拟买入年份归集',10.8,gray)
pos=[.04,.297,.393,.488,.588,.682,.781,.876,.956]
for i,v in enumerate(['方案','笔数','月买入天数','无买入月','胜率','最长连亏','全期净 R','去 2025','最大回撤']):
    text(pos[i],.835,v,10,gray,0,'right' if i else 'left')
line(.815)
for j,(key,label,col) in enumerate([('joint','联合环境  /  预设',blue),('reserve','预留仓位  /  探索',teal)]):
    r=s.loc[key];draw=a[a.env==key].drawdown.min()
    assert int(r['empty'])==(8 if key=='joint' else 1)
    for i,v in enumerate([label,int(r.n),int(r.median_days),int(r['empty']),f'{r.win:.1%}',int(r.streak),f'{r.net:+.2f}',f'{r.ex25:+.2f}',f'{draw:.2f}']):
        text(pos[i],.784-j*.052,v,11.7,col if i in [0,6,7] else ink,1,'right' if i else 'left')
line(.7)
text(.04,.658,'计入未平仓盈亏的累计净 R',13,ink,1)
text(.642,.658,'━━  联合环境',11,blue,1);text(.82,.658,'━━  预留仓位',11,teal,1)
ax=fig.add_axes([.083,.335,.846,.281])
dd=fig.add_axes([.083,.199,.846,.092],sharex=ax)
for c in (ax,dd):
    c.set_xlim(pd.Timestamp('2023-01-01').to_pydatetime(),pd.Timestamp('2026-09-20').to_pydatetime())
    c.spines[:].set_visible(False);c.tick_params(length=0,labelsize=9,colors=gray,pad=6)
    c.set_axisbelow(True);c.yaxis.grid(True,color=grid,lw=.8)
    c.axvspan(pd.Timestamp('2023-05-04'),pd.Timestamp('2025-09-22'),color='#F2F5F8',zorder=-1)
    c.xaxis.set_major_locator(md.MonthLocator(bymonth=(1,7)));c.xaxis.set_major_formatter(md.DateFormatter('%Y.%m'))
ax.tick_params(labelbottom=False);ax.set_ylim(-6,62);ax.set_yticks([0,15,30,45,60]);dd.set_yticks([0,-8,-16]);dd.set_ylim(-18,1)
text(.04,.309,'回撤 R',9.5,gray,1)
for key,col in [('joint',blue),('reserve',teal)]:
    q=a[a.env==key];ax.plot(q.date,q.marked,c=col,lw=1.55);dd.plot(q.date,q.drawdown,c=col,lw=1.3)
    val=q.marked.iloc[-1];ax.annotate(f'{val:.2f}',(q.date.iloc[-1],val),xytext=(5,1 if key=='reserve' else -3),textcoords='offset points',color=col,fontsize=9.5,weight='bold')
    if key=='reserve':
        peak=q[q.date=='2023-05-04'].iloc[0]
        ax.plot(peak.date,peak.marked,'o',c=teal,ms=5)
        ax.hlines(peak.marked,peak.date,pd.Timestamp('2025-09-22'),color=gray,lw=1,linestyle='--')
        ax.text(pd.Timestamp('2023-08-01'),51,'预留仓位版从 2023 年 5 月 4 日到 2025 年 9 月 22 日才收复前高',fontsize=10.1,color=ink)
        qmin=q.loc[q.drawdown.idxmin()]
        dd.plot(qmin.date,qmin.drawdown,'o',c=teal,ms=4)
        dd.annotate('−15.98R',xy=(qmin.date,qmin.drawdown),xytext=(16,0),textcoords='offset points',fontsize=9,color=teal,weight='bold')
text(.04,.116,'两种方案均受剑桥科技一笔 +30.14R 影响。预留仓位版去掉该笔和 2025 年，余下合计 +6.08R。',11.5,ink,1)
text(.04,.073,'月买入天数取含空白月的中位数。联合环境要求至少两只候选且首小时上涨家数过半。预留版在其他日期、此前持仓不足两只时可用半份风险。',9.5,gray)
text(.04,.043,'每日按收盘价估值，含部分卖出、预估退出滑点和费用。1R 为一份初始风险，未复利。历史模拟不能视为账户收益或未来盈利保证。',9.5,gray)
fig.savefig(D/'风险与频率.png');plt.close(fig)
