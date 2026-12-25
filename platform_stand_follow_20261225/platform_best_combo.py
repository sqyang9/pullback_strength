#!/usr/bin/env python3
import json,os,urllib.request
import numpy as np,pandas as pd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
BASE=os.path.dirname(os.path.abspath(__file__))
for f in ['/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc']:
 if os.path.exists(f): font_manager.fontManager.addfont(f)
plt.rcParams['font.family']='Noto Sans CJK JP'; plt.rcParams['axes.unicode_minus']=False
df=pd.read_csv(os.path.join(BASE,'platform_ta_trades.csv'),parse_dates=['date','entry_date','t0_date'])
df['score']=(df.ret20_pre>=.15).astype(int)+((df.vol_r>=.95)&(df.vol_r<=2)).astype(int)+(df.min_width_since>=.02).astype(int)+(df.amt20<=1.15e8).astype(int)+(df.ret60_pre<=.10).astype(int)
df['rs20']=df.ret20_pre-df.mkt_ret20_pre
clean=(df.boll_pctb<=1)&(df.kdj_golden5==0)&(df.macd_hist_expand==0)
thd=df.loc[df.env=='S','macd_dif_pct'].quantile(2/3); thb=df.loc[df.env=='S','boll_bw'].quantile(2/3)
combos={
 '形态v2全池':np.ones(len(df),bool),
 'S尾风':df.env=='S',
 'S+清单≥3+RS≤5pp':(df.env=='S')&(df.score>=3)&(df.rs20<=.05),
 '极致 S+清单≥4+RS≤5pp':(df.env=='S')&(df.score>=4)&(df.rs20<=.05),
 '极致+干净(未破上轨/无KDJ金叉/柱不扩张)':(df.env=='S')&(df.score>=4)&(df.rs20<=.05)&clean,
 '极致+DIF或带宽前1/3':(df.env=='S')&(df.score>=4)&(df.rs20<=.05)&((df.macd_dif_pct>=thd)|(df.boll_bw>=thb)),
}
rows=[]
for name,m in combos.items():
 d=df[m]; d17=d[d.year>=2017]; ex=d[~((d.date>='2024-09-01')&(d.date<='2024-11-30'))]
 exep=d[~(((d.date>='2015-01-01')&(d.date<='2015-12-31'))|((d.date>='2019-02-01')&(d.date<='2019-04-30'))|((d.date>='2024-09-01')&(d.date<='2024-11-30')))]
 vc=d.date.value_counts()
 rows.append(dict(combo=name,n=len(d),dates=d.date.nunique(),top3date_share=vc.head(3).sum()/len(d),
  p_up=(d.fwd20>0).mean(),p10=(d.mfe20>=.1).mean(),p20=(d.mfe20>=.2).mean(),fwd20=d.fwd20.mean(),med20=d.fwd20.median(),
  R=d.r_b20_net.mean(),Rwin=(d.r_b20_net>0).mean(),excess=d.excess20.mean(),
  n17=len(d17),p17=(d17.fwd20>0).mean(),R17=d17.r_b20_net.mean(),
  n_ex24=len(ex),p_ex24=(ex.fwd20>0).mean(),R_ex24=ex.r_b20_net.mean(),
  n_exep=len(exep),p_exep=(exep.fwd20>0).mean() if len(exep) else np.nan,R_exep=exep.r_b20_net.mean() if len(exep) else np.nan))
stats=pd.DataFrame(rows); stats.to_csv(os.path.join(BASE,'platform_best_combo_stats.csv'),index=False)
print(stats.round(3).to_string(index=False)); print('DIF tercile',thd,'BW tercile',thb)
pool=df[combos['极致 S+清单≥4+RS≤5pp']].copy()
rng=np.random.default_rng(20261225); order=rng.permutation(len(pool)); picked=[];seen=set()
for i in order:
 r=pool.iloc[i]
 if r.sym in seen: continue
 picked.append(r);seen.add(r.sym)
 if len(picked)==6: break
names={}
try: names={r['symbol']:r['name'] for r in json.load(open(os.path.join(BASE,'data/_list.json')))}
except Exception: pass
HDR={"Referer":"https://finance.sina.com.cn","User-Agent":"Mozilla/5.0"}
def fetch(sym):
 req=urllib.request.Request("https://money.finance.sina.com.cn/quotes_service/api/json_v2.php/CN_MarketData.getKLineData?symbol="+sym+"&scale=240&ma=no&datalen=10000",headers=HDR)
 kl=json.loads(urllib.request.urlopen(req,timeout=30).read().decode('utf-8','ignore'))
 x=pd.DataFrame(kl);x['date']=pd.to_datetime(x['day'])
 for c in ['open','high','low','close','volume']: x[c]=x[c].astype(float)
 return x.sort_values('date').drop_duplicates('date').reset_index(drop=True)
fig,axes=plt.subplots(3,2,figsize=(19,14))
summ=[]
for ax,r in zip(axes.flat,picked):
 x=fetch(r.sym); d=int(x.index[x.date==r.date][0]); scale=float(x.loc[d,'close'])/float(r.close)
 sub=x.iloc[d-99:d+22].reset_index(drop=True)  # 100 pre incl trigger +21 reveal
 for i,row in sub.iterrows():
  col='#c0392b' if row.close>=row.open else '#27ae60'
  if i>=100: ax.axvspan(i-.5,i+.5,color='#fff3cd',alpha=.55,zorder=0)
  ax.plot([i,i],[row.low,row.high],color=col,lw=.9);ax.plot([i,i],[row.open,row.close],color=col,lw=2.6)
 pivot=float(r.pivot)*scale; entry=float(r.entry)*scale
 ax.axhline(pivot,color='blue',ls='--',lw=1.2); ax.axhline(entry,color='purple',ls=':',lw=1.1)
 ax.axvline(99,color='purple',lw=1.4); ax.scatter([100],[entry],marker='^',color='purple',s=95,zorder=6)
 ex=100+int(r.hold_b20); exitp=entry+float(r.r_b20)*(entry-pivot)
 ax.scatter([ex],[exitp],marker='x',color='black',s=110,linewidths=2.2,zorder=6)
 ax.set_title(f"{names.get(r.sym,'')} {r.sym[-6:]} 触发{str(r.date)[:10]} age{int(r.age)} 宽{r.width:.1%} 清单{int(r.score)}/5 RS{r.rs20*100:.0f}pp\nbreadth{r.breadth60:.2f} 市场20日{r.mkt_ret20_pre:.0%} 买{entry:.2f} pivot{pivot:.2f} R{r.r_b20_net:+.2f} 20日{r.fwd20:+.1%}",fontsize=10.5,loc='left')
 ax.grid(alpha=.2);ax.set_xlim(-2,123)
 ax.set_xticks([0,50,99,120]);ax.set_xticklabels([str(sub.loc[t,'date'])[:10] for t in [0,50,99,120]],fontsize=8)
 summ.append(dict(sym=r.sym,name=names.get(r.sym,''),date=str(r.date)[:10],entry_date=str(r.entry_date)[:10],age=int(r.age),width=float(r.width),score=int(r.score),rs20=float(r.rs20),breadth=float(r.breadth60),mkt20=float(r.mkt_ret20_pre),entry=entry,pivot=pivot,fwd20=float(r.fwd20),mfe20=float(r.mfe20),R=float(r.r_b20_net),exit=str(r.exit_b20)))
fig.suptitle('最有增益组合随机6例：S尾风+清单≥4+RS≤5pp（种子20261225，池323笔）｜左100日+黄底买后20日｜紫三角次日开盘买，蓝虚线pivot',fontsize=14,fontweight='bold')
fig.tight_layout(rect=[0,0,1,.97]);out=os.path.join(BASE,'platform_best_combo.png');fig.savefig(out,dpi=150)
pd.DataFrame(summ).to_csv(os.path.join(BASE,'platform_best_combo_cases.csv'),index=False)
print(pd.DataFrame(summ).to_string(index=False));print(out)
