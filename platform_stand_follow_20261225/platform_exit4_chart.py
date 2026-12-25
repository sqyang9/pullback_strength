#!/usr/bin/env python3
import json,os,urllib.request
import numpy as np,pandas as pd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
BASE=os.path.dirname(os.path.abspath(__file__))
for f in ['/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc']:
    if os.path.exists(f): font_manager.fontManager.addfont(f)
plt.rcParams['font.family']='Noto Sans CJK JP'; plt.rcParams['axes.unicode_minus']=False
FEE=0.003; SEED=2026122503
stats=pd.read_csv(os.path.join(BASE,'platform_exit4_stats.csv')).set_index('label')
# --- random cases via sina (same pool rule as narrow_cases) ---
HDR={"Referer":"https://finance.sina.com.cn","User-Agent":"Mozilla/5.0"}
def fetch(sym):
    req=urllib.request.Request("https://money.finance.sina.com.cn/quotes_service/api/json_v2.php/"
        f"CN_MarketData.getKLineData?symbol={sym}&scale=240&ma=no&datalen=10000",headers=HDR)
    kl=json.loads(urllib.request.urlopen(req,timeout=30).read().decode('utf-8','ignore'))
    df=pd.DataFrame(kl); df['date']=pd.to_datetime(df['day'])
    for c in ['open','high','low','close','volume']: df[c]=df[c].astype(float)
    df=df.sort_values('date').drop_duplicates('date').reset_index(drop=True)
    return df[(df.close>0)&(df.volume>0)].reset_index(drop=True)
q=pd.read_csv(os.path.join(BASE,'platform_forming_5pct_candidate_trades.csv'),parse_dates=['date','entry_date','t0_date'])
pool=q[(q.closes_below_before==0)&(~q.already_conf.astype(bool))&(q.entry_width.between(0.02,0.09))&
       (~q.entry_limitup.astype(bool))&(q.d>=100)&q.mfe20.notna()&q.fwd20.notna()].copy()
names={}
try: names={r['symbol']:r['name'] for r in json.load(open(os.path.join(BASE,'data/_list.json')))}
except Exception: pass
rng=np.random.default_rng(SEED); order=rng.permutation(len(pool))
picked,seen,skipped=[],set(),[]
for i in order:
    if len(picked)>=6: break
    r=pool.iloc[i]
    if r.sym in seen: continue
    try:
        df=fetch(r.sym); hit=df.index[df.date==r.date]; ehit=df.index[df.date==r.entry_date]
        assert len(hit) and len(ehit); d,e=int(hit[0]),int(ehit[0])
        assert e==d+1 and d>=99 and e+19<len(df)
    except Exception as ex: skipped.append((r.sym,str(ex))); continue
    picked.append((r,df,d,e)); seen.add(r.sym)
print('picked',[(r.sym,str(r.date)[:10]) for r,_,_,_ in picked],'skipped',skipped); assert len(picked)==6

def exit4(fwd,entry,pivot):
    H=fwd.high.values/entry-1; L=fwd.low.values/entry-1; P=fwd.close.values/entry-1
    piv=pivot/entry-1; mfe=np.maximum.accumulate(H)
    for d in range(1,20):
        if L[d]<=-0.08: return d,'价格止损-8%',-0.08
        if d<19:
            if P[d]<=piv: return d,'结构止损收破pivot',P[d]
            if d<=5 and P[d]<-0.02 and P[d-1]<-0.02 and mfe[d]<0.03: return d,'逻辑止损跟随失效',P[d]
            if d==4 and P[d]<=0 and mfe[d]<0.03: return d,'时间止损第5日未展开',P[d]
            if d==9 and P[d]<0.02 and mfe[d]<0.05: return d,'时间止损第10日未展开',P[d]
    return 19,'到期20日',P[19]

fig=plt.figure(figsize=(19,27))
gs=fig.add_gridspec(8,2,height_ratios=[1.15,1.15,1,1,1,1,1,1],hspace=0.55,wspace=0.18)
# stats panels
labels=['无退出(20日到期)','仅价格-8%','价格+结构','价格+结构+时间','价格+结构+逻辑','四种全开','四种全开+20%封顶']
short=['无退出','仅价格','+结构','+时间','+逻辑','四种全开','全开+封顶']
ax=fig.add_subplot(gs[0,0]); x=np.arange(len(labels))
ax.bar(x-0.2,[stats.loc[l,'exp_R'] for l in labels],0.4,label='期望R/笔',color='#2471a3')
ax.bar(x+0.2,[stats.loc[l,'exp_R_per10d'] for l in labels],0.4,label='期望R/10持有日',color='#f39c12')
for i,l in enumerate(labels):
    ax.text(i-0.2,stats.loc[l,'exp_R']+0.02,f"{stats.loc[l,'exp_R']:+.2f}",ha='center',fontsize=9)
    ax.text(i+0.2,stats.loc[l,'exp_R_per10d']+0.02,f"{stats.loc[l,'exp_R_per10d']:+.2f}",ha='center',fontsize=9)
ax.set_xticks(x); ax.set_xticklabels(short,rotation=20); ax.set_title('组合消融：退出降单笔期望，省持有时间',fontsize=13,fontweight='bold'); ax.legend(); ax.grid(alpha=.2,axis='y')
ax=fig.add_subplot(gs[0,1])
ax.bar(x-0.2,[stats.loc[l,'tail_capture10']*100 for l in labels],0.4,label='本可+20%中退出≥+10%',color='#148f77')
ax.bar(x+0.2,[stats.loc[l,'tail_capture15']*100 for l in labels],0.4,label='退出≥+15%',color='#7d3c98')
for i,l in enumerate(labels): ax.text(i-0.2,stats.loc[l,'tail_capture10']*100+1,f"{stats.loc[l,'tail_capture10']*100:.0f}%",ha='center',fontsize=9)
ax.set_xticks(x); ax.set_xticklabels(short,rotation=20); ax.set_ylim(0,100); ax.set_title('右尾保留：提前退出砍掉一部分大赢家落袋',fontsize=13,fontweight='bold'); ax.legend(); ax.grid(alpha=.2,axis='y')
ax=fig.add_subplot(gs[1,0])
kinds=['价格止损','结构止损','逻辑止损','时间止损','到期20日']; cols=['#c0392b','#2471a3','#7d3c98','#f39c12','#148f77']
vals=[stats.loc['四种全开','exit_'+k]*100 for k in kinds]
ax.barh(kinds[::-1],vals[::-1],color=cols[::-1])
for i,v in enumerate(vals[::-1]): ax.text(v+0.5,i,f'{v:.1f}%',va='center',fontsize=11)
ax.set_xlim(0,45); ax.set_title('四种全开：谁先触发（价格最后防线只占8.4%）',fontsize=13,fontweight='bold'); ax.grid(alpha=.2,axis='x')
ax=fig.add_subplot(gs[1,1])
env=['四种全开 A级','四种全开','四种全开 2017后','四种全开 C级']; eshort=['A级','全期','2017后','C级(当前类)']
ax.bar(eshort,[stats.loc[l,'exp_R'] for l in env],color=['#148f77','#2471a3','#5d6d7e','#c0392b'])
for i,l in enumerate(env): ax.text(i,stats.loc[l,'exp_R']+(0.03 if stats.loc[l,'exp_R']>=0 else -0.08),f"{stats.loc[l,'exp_R']:+.2f}R",ha='center',fontsize=11,fontweight='bold')
ax.axhline(0,color='k',lw=1); ax.set_title('环境分水岭：C级四种退出也救不回',fontsize=13,fontweight='bold'); ax.grid(alpha=.2,axis='y')

summary=[]
for ri,(r,df,d,e) in enumerate(picked):
    ax=fig.add_subplot(gs[2+ri,:])
    scale=float(df.loc[d,'close'])/float(r.close); pivot=float(r.pivot)*scale; entry=float(df.loc[e,'open'])
    pre=df.iloc[d-99:d+1].reset_index(drop=True); fwd=df.iloc[e:e+20].reset_index(drop=True)
    full=pd.concat([pre,fwd],ignore_index=True)
    ev_day,ev_kind,exit_ret=exit4(fwd,entry,pivot); exit_price=entry*(1+exit_ret)
    R=(exit_ret-FEE)/float(r.entry_width); name=names.get(r.sym,'')
    grade='A级' if r.breadth60>0.6 else ('B级' if r.breadth60>=0.5 else 'C级')
    highs=fwd.high.values/entry-1; mfe_j=int(np.argmax(highs)); mfe=float(highs[mfe_j])
    summary.append(dict(case=ri+1,sym=r.sym,name=name,trigger=str(r.date)[:10],entry_date=str(r.entry_date)[:10],
        grade=grade,entry=entry,pivot=pivot,exit_kind=ev_kind,exit_day=ev_day+1,ret_net=exit_ret-FEE,R=R,mfe20=mfe))
    ax.axvspan(99.5,119.5,color='#f9e79f',alpha=0.35,zorder=0)
    ax.text(49.5,0.97,'过去100日（含触发日）',ha='center',va='top',fontsize=10,color='#555',transform=ax.get_xaxis_transform())
    ax.text(109.5,0.97,'买入后20日',ha='center',va='top',fontsize=10,color='#7d6608',transform=ax.get_xaxis_transform())
    for i,row in full.iterrows():
        col='#c0392b' if row.close>=row.open else '#27ae60'
        ax.plot([i,i],[row.low,row.high],color=col,lw=0.9,zorder=3)
        ax.plot([i,i],[row.open,row.close],color=col,lw=3.0,zorder=3)
    ax.axhline(pivot,color='blue',ls='--',lw=1.3); ax.text(1,pivot,f' pivot结构失效 {pivot:.2f}',color='blue',fontsize=10,va='bottom',bbox=dict(facecolor='white',alpha=.75,edgecolor='none',pad=1))
    ax.scatter([100],[entry],marker='^',color='purple',s=170,zorder=7,edgecolors='white')
    ax.annotate(f"买点 {str(r.entry_date)[:10]} {entry:.2f}",xy=(100,entry),xytext=(66,0.88),textcoords=('data','axes fraction'),fontsize=10.5,color='purple',fontweight='bold',bbox=dict(facecolor='white',alpha=.85,edgecolor='purple',pad=2),arrowprops=dict(arrowstyle='->',color='purple'))
    for y,col,ls,lab in [(entry*0.92,'#c0392b','-',f'价格止损-8% {entry*0.92:.2f}'),(entry*1.10,'#148f77','--',f'+10% {entry*1.10:.2f}'),(entry*1.20,'#148f77','-',f'+20% {entry*1.20:.2f}')]:
        ax.plot([99.5,119.5],[y,y],color=col,ls=ls,lw=1.5,zorder=4); ax.text(119.7,y,lab,color=col,fontsize=9.5,va='center',fontweight='bold')
    for xd,lab in [(104,'第5日\n时间/逻辑检查'),(109,'第10日\n时间检查')]:
        ax.axvline(xd,color='#f39c12',ls=':',lw=1.4); ax.text(xd,0.03,lab,ha='center',fontsize=8.5,color='#935116',transform=ax.get_xaxis_transform())
    ax.scatter([100+mfe_j],[float(fwd.loc[mfe_j,'high'])],marker='*',color='#b7950b',s=300,zorder=7,edgecolors='white')
    ax.scatter([100+ev_day],[exit_price],marker='x',color='black',s=180,linewidths=3,zorder=8)
    ax.annotate(f'{ev_kind} 第{ev_day+1}日 R={R:+.2f}',xy=(100+ev_day,exit_price),xytext=(101,0.08),textcoords=('data','axes fraction'),fontsize=11,fontweight='bold',bbox=dict(facecolor='white',alpha=.9,edgecolor='black',pad=2),arrowprops=dict(arrowstyle='->',color='black'))
    ax.set_xlim(-2,132); ax.grid(alpha=.2)
    ticks=[0,25,50,75,99,109,119]; ax.set_xticks(ticks); ax.set_xticklabels([str(full.loc[t,'date'])[:10] for t in ticks],fontsize=9)
    ax.set_title(f"案例{ri+1} {name} {r.sym[-6:]}｜{grade} breadth{r.breadth60:.2f} 宽{r.width:.1%} age{int(r.age)}｜{ev_kind} 第{ev_day+1}日 R={R:+.2f} 最大空间{mfe:+.1%}",fontsize=12.5,loc='left',fontweight='bold',color='#c0392b' if R>0 else '#1e8449')
fig.suptitle(f'平台站稳 v2 四种退出事先定义｜9,795笔消融 + 随机6例K线（种子{SEED}，不挑结果）\n价格-8%最后防线｜结构收破pivot｜时间第5/10日未展开｜逻辑连续弱于买点且未摸+3%｜红涨绿跌',fontsize=16,fontweight='bold')
out=os.path.join(BASE,'platform_exit4.png'); fig.savefig(out,dpi=140,bbox_inches='tight'); print(out)
sdf=pd.DataFrame(summary); sdf.to_csv(os.path.join(BASE,'platform_exit4_cases.csv'),index=False); print(sdf.to_string(index=False))
