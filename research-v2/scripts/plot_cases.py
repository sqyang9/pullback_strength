import pandas as pd, numpy as np, requests, json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

cand = pd.read_csv('/home/hatch/workspace/pullback-replication/candidates.csv', parse_dates=['date'])
strict = cand[(cand.vol3<=0.75)&(cand.tr5_pre<=0.70)&(cand.atr5_20<=0.85)].copy()
print('strict approx', len(strict))
samp = strict.sample(6, random_state=7).sort_values('date')
print(samp[['sym','date','width','mfe20','mfe60','r_trail']].to_string())

def fetch(sym):
    url='https://money.finance.sina.com.cn/quotes_service/api/json_v2.php/CN_MarketData.getKLineData'
    r=requests.get(url, params={'symbol':sym,'scale':'240','ma':'no','datalen':'8000'}, timeout=30,
                   headers={'User-Agent':'Mozilla/5.0'})
    kl=r.json()
    df=pd.DataFrame(kl); df['date']=pd.to_datetime(df['day'])
    for c in ['open','high','low','close','volume']: df[c]=df[c].astype(float)
    return df.sort_values('date').reset_index(drop=True)

fig, axes = plt.subplots(3,2, figsize=(15,13))
for ax,(_,s) in zip(axes.flat, samp.iterrows()):
    df=fetch(s.sym)
    i=df.index[df.date==s.date]
    if len(i)==0: ax.set_title(f"{s.sym} {s.date.date()} no data"); continue
    t1=i[0]; lo=max(0,t1-70); hi=min(len(df),t1+61)
    d=df.iloc[lo:hi].reset_index(drop=True); x=np.arange(len(d)); c=t1-lo
    E=d.close[c]; P=E*(1-s.width)
    for j,row in d.iterrows():
        col='#d32f2f' if row.close>=row.open else '#2e7d32'
        ax.plot([j,j],[row.low,row.high],color=col,lw=0.7)
        ax.add_patch(Rectangle((j-0.35,min(row.open,row.close)),0.7,max(abs(row.close-row.open),E*0.0005),color=col))
    for w,ls in [(10,'-'),(20,'-'),(60,'--')]:
        ma=df.close.rolling(w).mean().iloc[lo:hi].values
        ax.plot(x,ma,lw=0.9,ls=ls,label=f'MA{w}')
    ax.axhline(P,color='purple',lw=1.2,ls=':'); ax.text(0,P*1.005,f'pivot/stop P={P:.2f}',color='purple',fontsize=8)
    ax.axhline(E,color='blue',lw=1,ls=':'); ax.text(0,E*1.005,f'entry E={E:.2f}',color='blue',fontsize=8)
    ax.annotate('BUY\n(T1 close)',(c,E),xytext=(c-14,E*1.09),color='blue',fontsize=9,
                arrowprops=dict(arrowstyle='->',color='blue'))
    # trailing exit sim
    maxc=E; exit_i=None; exit_p=None
    for k in range(c+1,len(d)):
        protect=max(P,0.85*maxc)
        if d.low[k]<=protect:
            exit_i=k; exit_p=d.open[k] if d.open[k]<protect else protect; break
        maxc=max(maxc,d.close[k])
    if exit_i is None: exit_i=len(d)-1; exit_p=d.close[exit_i]
    ax.annotate(f'SELL {exit_p:.2f}\nR={s.r_trail:.2f}',(exit_i,exit_p),xytext=(exit_i-16,exit_p*0.90),color='darkred',fontsize=9,
                arrowprops=dict(arrowstyle='->',color='darkred'))
    ax.set_title(f"{s.sym}  signal {s.date.date()}  width={s.width:.1%}  MFE20={s.mfe20:.1%} MFE60={s.mfe60:.1%}  R_trail={s.r_trail:.2f}",fontsize=10)
    ax.legend(fontsize=7,loc='upper left'); ax.grid(alpha=0.2)
    ticks=x[::20]; ax.set_xticks(ticks); ax.set_xticklabels([str(d.date[t].date()) for t in ticks],rotation=30,fontsize=7)
plt.tight_layout()
out='/home/hatch/workspace/pullback-replication/cases_random6.png'
plt.savefig(out,dpi=130); print(out)
