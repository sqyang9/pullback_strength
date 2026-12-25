#!/usr/bin/env python3
import os,sys,json
import numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
sys.path.insert(0,os.path.join(os.path.dirname(os.path.abspath(__file__)),'daily'))
import signals as S
BASE=os.path.dirname(os.path.abspath(__file__))
for f in ['/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc']:
    font_manager.fontManager.addfont(f)
plt.rcParams['font.family']='Noto Sans CJK JP'
plt.rcParams['axes.unicode_minus']=False

q=pd.read_csv(os.path.join(BASE,'platform_forming_5pct_candidate_trades.csv'),parse_dates=['date','entry_date','t0_date'])
# stats chart from precomputed exploration (candidate age5-9 spacing20)
fig,axes=plt.subplots(2,2,figsize=(13,9))
# era b20 approx from run: use q directly
eras=[('≤2016',q[q.year<=2016]),('2017-21',q[q.year.between(2017,2021)]),('2022+',q[q.year>=2022])]
ax=axes[0,0]
vals=[g.r_b20_net.mean() for _,g in eras]; wins=[(g.r_b20_net>0).mean() for _,g in eras]
ax.bar([e[0] for e in eras],vals,color=['#999','#c0392b','#c0392b'])
for i,(v,w) in enumerate(zip(vals,wins)): ax.text(i,v+.02,f'{v:+.2f}R\n胜率{w:.0%}',ha='center',fontsize=10)
ax.axhline(0,color='k',lw=.8);ax.set_title('候选定义：20日退出期望R（摩擦0.30%）');ax.set_ylim(-.1,max(vals)*1.35)
ax=axes[0,1]
tiers=[('breadth<0.5',q[q.breadth60<.5]),('0.5-0.6',q[q.breadth60.between(.5,.6)]),('>0.6',q[q.breadth60>.6])]
vals=[g.r_b20_net.mean() for _,g in tiers]
ax.bar([t[0] for t in tiers],vals,color=['#27ae60','#999','#c0392b'])
for i,v in enumerate(vals): ax.text(i,v+(.03 if v>=0 else -.08),f'{v:+.2f}R',ha='center')
ax.axhline(0,color='k',lw=.8);ax.set_title('环境分层：站上MA60占比 breadth60')
ax=axes[1,0]
y=q.groupby('year').r_b20_net.mean()
ax.bar(y.index.astype(str),y.values,color=np.where(y.values>=0,'#c0392b','#27ae60'))
ax.axhline(0,color='k',lw=.8);ax.set_title('逐年20日期望R（牛市年驱动）');ax.tick_params(axis='x',rotation=60,labelsize=8)
ax=axes[1,1]
ax.hist(q.r_b20_net.clip(-2,6),bins=50,color='#5d6d7e')
ax.axvline(0,color='k');ax.axvline(q.r_b20_net.median(),color='#27ae60',ls='--',label=f"中位{q.r_b20_net.median():.2f}R")
ax.axvline(q.r_b20_net.mean(),color='#c0392b',ls='--',label=f"均值{q.r_b20_net.mean():+.2f}R")
ax.legend();ax.set_title('R分布：多数-1R，靠右尾')
fig.suptitle('平台形成中宽度4-6%候选（age5-9，未破pivot，box≤30%，ret60≤20%）',fontsize=14)
fig.tight_layout(rect=[0,0,1,.96]);fig.savefig(os.path.join(BASE,'platform_forming_5pct_stats.png'),dpi=160)
plt.close(fig)

# K-line cases: 2017+, deterministic quantile picks wins/losses
names={}
try:
    rows=json.load(open(os.path.join(BASE,'data/_list.json')));names={r['symbol']:r['name'] for r in rows}
except Exception: pass
qq=q[q.year>=2017].copy()
wins=qq[qq.r_b20_net.between(1,8)].sort_values('r_b20_net')
loss=qq[qq.r_b20_net<-0.9].sort_values('date')
# spread picks
def spread(df,k=6):
    if len(df)<=k:return df
    idx=np.linspace(0,len(df)-1,k).round().astype(int)
    return df.iloc[idx]
cases=pd.concat([spread(wins),spread(loss)]).reset_index(drop=True)
fig,axes=plt.subplots(3,4,figsize=(18,12))
for ax,(_,r) in zip(axes.flat,cases.iterrows()):
    raw,fac=S.load_raw(os.path.join(BASE,'data',r.sym+'.pkl'))
    df=S.qfq_df(raw,fac,200)
    d=int(r.d); lo=max(0,d-35); hi=min(len(df),d+31)
    sub=df.iloc[lo:hi].reset_index(drop=True)
    for i,row in sub.iterrows():
        col='#c0392b' if row.close>=row.open else '#27ae60'
        ax.plot([i,i],[row.low,row.high],color=col,lw=.8)
        ax.plot([i,i],[row.open,row.close],color=col,lw=2.2)
    ti=d-lo
    ax.axhline(r.pivot,color='blue',ls='--',lw=1,label='pivot')
    ax.axvline(ti,color='orange',lw=1.2)
    ax.scatter([ti+1],[r.entry],marker='^',color='purple',s=45,zorder=5)
    ax.set_title(f"{names.get(r.sym,'')} {r.sym[-6:]} {str(r.date)[:10]}\n宽{r.width:.1%} age{int(r.age)} R20={r.r_b20_net:+.2f} breadth{r.breadth60:.2f}",fontsize=10)
    ax.tick_params(labelsize=7);ax.grid(alpha=.2)
fig.suptitle('候选K线案例（2017后，胜/负各6，橙线=触发日，紫三角=次日开盘，蓝虚线=pivot止损）',fontsize=14)
fig.tight_layout(rect=[0,0,1,.96]);fig.savefig(os.path.join(BASE,'platform_forming_5pct_cases.png'),dpi=150)
print(cases[['sym','date','width','age','r_b20_net','breadth60']].to_string(index=False))
