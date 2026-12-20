import pandas as pd, numpy as np, os
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from trough import load_stock, DATA
plt.rcParams['font.family']='DejaVu Sans'
BASE=os.path.dirname(os.path.abspath(__file__))
s=pd.read_csv(os.path.join(BASE,'trough_signals.csv'),parse_dates=['date','buy_date','exit_date'])
m=s[s.main==True]
samp=m.sample(6,random_state=42).sort_values('date')
print(samp[['sym','date','dd','volr','r_trail','mfe60']].to_string())
fig,axes=plt.subplots(3,2,figsize=(15,13))
for ax,(_,r) in zip(axes.flat,samp.iterrows()):
    df=load_stock(os.path.join(DATA,r.sym+'.pkl'))
    i=df.index[df.date==r.date][0]; lo=max(0,i-70); hi=min(len(df),i+61)
    d=df.iloc[lo:hi].reset_index(drop=True); x=np.arange(len(d)); c=i-lo
    for j,row in d.iterrows():
        col='#d32f2f' if row.close>=row.open else '#2e7d32'
        ax.plot([j,j],[row.low,row.high],color=col,lw=0.7)
        ax.add_patch(Rectangle((j-0.35,min(row.open,row.close)),0.7,max(abs(row.close-row.open),r.E*0.0005),color=col))
    for w in [20,60]:
        ax.plot(x,df.close.rolling(w).mean().iloc[lo:hi].values,lw=0.9,label=f'MA{w}')
    ax.axhline(r.stop,color='purple',ls=':',lw=1.2); ax.text(0,r.stop*1.01,f"stop {r.stop:.2f}",color='purple',fontsize=8)
    ax.annotate(f"confirm\nbuy {r.E:.2f}",(c+1,r.E),xytext=(c-16,r.E*1.12),color='blue',fontsize=9,arrowprops=dict(arrowstyle='->',color='blue'))
    xi=df.index[df.date==r.exit_date][0]-lo
    ax.annotate(f"sell {r.exit_p:.2f}\nR={r.r_trail:.2f}",(xi,r.exit_p),xytext=(xi-16,r.exit_p*0.88),color='darkred',fontsize=9,arrowprops=dict(arrowstyle='->',color='darkred'))
    ax.set_title(f"{r.sym} {r.date.date()} dd={r.dd:.0%} volr={r.volr:.1f} width={r.width:.0%} MFE60={r.mfe60:.0%} R={r.r_trail:.2f}",fontsize=10)
    ax.legend(fontsize=7); ax.grid(alpha=0.2)
    ticks=x[::20]; ax.set_xticks(ticks); ax.set_xticklabels([str(d.date[t].date()) for t in ticks],rotation=30,fontsize=7)
plt.tight_layout(); plt.savefig(os.path.join(BASE,'trough_cases6.png'),dpi=130)

st=pd.read_csv(os.path.join(BASE,'trough_stats.csv'))
sel=st.iloc[[0,2,4,5,12,13,14,15,20,21]]
fig,ax=plt.subplots(figsize=(12,6))
y=np.arange(len(sel))
ax.barh(y,sel.r_mean,color=['#888' if '随机' in l else '#2e7d32' for l in sel.label])
ax.errorbar(sel.r_mean,y,xerr=[sel.r_mean-sel.ci_lo,sel.ci_hi-sel.r_mean],fmt='none',ecolor='k',capsize=3)
ax.axvline(0,color='k',lw=0.8); ax.axvline(0.89,color='blue',ls='--',label='platform balanced +0.89R')
ax.set_yticks(y); ax.set_yticklabels([f"{l} (n={n})" for l,n in zip(sel.label,sel.n)],fontsize=9)
ax.set_xlabel('mean R (month-block bootstrap 95% CI)'); ax.legend(); ax.grid(alpha=0.2,axis='x')
plt.tight_layout(); plt.savefig(os.path.join(BASE,'trough_groups.png'),dpi=130)
print('done')
