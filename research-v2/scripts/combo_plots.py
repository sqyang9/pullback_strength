import pandas as pd, numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams['font.family']=['DejaVu Sans']
BASE='/home/hatch/workspace/pullback-replication'
sig=pd.read_csv(f'{BASE}/combo_signals.csv',parse_dates=['buy_date','exit_date'])
states=['强势','震荡','熊末深跌']; forms=['平台','VCP','trough']
labels={'平台':'Platform','VCP':'VCP','trough':'Trough'}
stlab={'强势':'Strong','震荡':'Range','熊末深跌':'Bear-end'}
M=np.full((3,3),np.nan); N=np.zeros((3,3),int)
for i,st in enumerate(states):
    for j,f in enumerate(forms):
        g=sig[(sig.state==st)&(sig.form==f)]; N[i,j]=len(g)
        if len(g)>=5: M[i,j]=g.r.mean()
fig,ax=plt.subplots(figsize=(7,5))
im=ax.imshow(M,cmap='RdYlGn',vmin=-0.3,vmax=1.1)
ax.set_xticks(range(3)); ax.set_xticklabels([labels[f] for f in forms])
ax.set_yticks(range(3)); ax.set_yticklabels([stlab[s] for s in states])
for i in range(3):
    for j in range(3):
        t=f"n={N[i,j]}\n{M[i,j]:+.2f}R" if not np.isnan(M[i,j]) else f"n={N[i,j]}\n-"
        ax.text(j,i,t,ha='center',va='center',fontsize=11)
ax.set_title('Market state x pattern: mean R (n signals)')
plt.colorbar(im); plt.tight_layout(); plt.savefig(f'{BASE}/combo_heatmap.png',dpi=130)

def dedupe(df):
    df=df.sort_values('buy_date'); kept=[]; until={}
    for _,s in df.iterrows():
        if s.sym in until and s.buy_date<=until[s.sym]: continue
        kept.append(s); until[s.sym]=s.exit_date
    return pd.DataFrame(kept)
def cap(df,n):
    df=df.sort_values('buy_date'); kept=[]; exits=[]
    for _,s in df.iterrows():
        exits=[e for e in exits if e>=s.buy_date]
        if len(exits)>=n: continue
        kept.append(s); exits.append(s.exit_date)
    return pd.DataFrame(kept)
fig,ax=plt.subplots(figsize=(11,6))
for label,df in [('All three, cap10',cap(dedupe(sig),10)),
                 ('All three, cap5',cap(dedupe(sig),5)),
                 ('Platform only',dedupe(sig[sig.form=="平台"])),
                 ('VCP only',dedupe(sig[sig.form=="VCP"])),
                 ('Trough only, cap10',cap(dedupe(sig[sig.form=="trough"]),10))]:
    h=df.sort_values('exit_date'); ax.plot(h.exit_date,h.r.cumsum(),label=f"{label} (n={len(h)}, {h.r.sum():.0f}R)")
ax.axhline(0,color='k',lw=0.8); ax.legend(); ax.grid(alpha=0.3)
ax.set_title('Cumulative R by exit date (1R risk per trade)')
plt.tight_layout(); plt.savefig(f'{BASE}/combo_cumr.png',dpi=130)
print('done')
